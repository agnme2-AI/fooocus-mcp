"""SSE/HTTP → stdio bridge proxy for Fooocus MCP server."""
import asyncio
import time
import json
import os
import sys
import uuid
from pathlib import Path

try:
    from aiohttp import web
except ImportError:
    print("[BRIDGE] ERROR: Install aiohttp first:", file=sys.stderr)
    sys.exit(1)

_log_lines = []
def L(m):
    t = str(m)
    _log_lines.append(t)
    with open("bridge_debug.log", "a") as f:
        f.write(f"[BRIDGE] {t}\n")
    sys.stderr.write(f"[BRIDGE] {t}\n")
    sys.stderr.flush()


class SessionProxy:
    """Manages SSE sessions (GET /mcp) and a single streamable HTTP worker."""

    def __init__(self, cmd_args, env=None):
        self.cmd_args = cmd_args
        self.env = {**os.environ}
        if env:
            self.env.update(env)
        self.sessions = {}  # SSE sessions by sid
        self.worker_proc = None
        self.worker_ready = asyncio.Event()
        self._pending = {}   # req_id -> Future for response correlation
        self._reader_tasks = []
        self._ready_event = None  # Per-spawn ready event, set by drain_stderr
        # Spawn guard: prevent >1 concurrent spawn (single worker model)
        self._spawn_lock = asyncio.Lock()
        self._total_spawns = 0

    async def _kill_process(self, proc):
        """Reliably kill a subprocess and its children on Windows.

        Order: taskkill /F /T → proc.kill() → explicit pipe close → wait().
        The explicit close prevents "Bad file descriptor" errors in the bridge.
        """
        pid = None
        if proc:
            pid = getattr(proc, 'pid', None)
        
        if not pid:
            return  # Nothing to kill

        L(f"Killing worker PID={pid} (returncode={getattr(proc, 'returncode', '?')})")
        try:
            import subprocess as sp
            await asyncio.get_event_loop().run_in_executor(
                None, lambda: sp.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
            )
        except Exception as e:
            L(f"taskkill failed for PID={pid}: {e}")

        if proc:
            try:
                proc.kill()
            except Exception:
                pass

        # Explicitly close pipes to release file descriptors
        for pipe_name in ('stdin', 'stdout', 'stderr'):
            pipe = getattr(proc, pipe_name, None)
            if pipe:
                try:
                    pipe.close()
                except Exception:
                    pass

        if proc:
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except (asyncio.TimeoutError, Exception):
                pass
        
        L(f"Worker PID={pid} cleanup done")

    def _start_readers(self, proc):
        """Start stdout/stderr readers for a worker."""
        # Cancel old reader tasks first
        for t in self._reader_tasks:
            t.cancel()
        self._reader_tasks = []

        async def read_stdout():
            buf = b""
            try:
                while True:
                    data = await proc.stdout.read(65536)
                    if not data:
                        break  # Worker stdout closed
                    buf += data
                    while b"\n" in buf:
                        line_bytes, buf = buf.split(b"\n", 1)
                        line = line_bytes.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            msg = json.loads(line)
                            rid = msg.get("id")
                            if rid is not None and rid in self._pending:
                                fut = self._pending.pop(rid)
                                if not fut.done():
                                    fut.set_result(msg)
                        except (json.JSONDecodeError, ValueError):
                            pass  # Non-JSON output from Worker
            except Exception as e:
                L(f"read_stdout err: {e}")

        async def drain_stderr():
            try:
                while True:
                    data = await proc.stderr.read(65536)
                    if not data:
                        break
                    text = data.decode("utf-8", errors="replace")
                    for line in text.split("\n"):
                        L(f"WK_ERR: {line[:200]}")
                        # Signal worker ready when manual dispatch loop starts
                        if getattr(self, '_ready_event', None) and not self._ready_event.is_set():
                            if "[MCP-BRIDGE] Manual dispatch loop started" in line:
                                self._ready_event.set()
            except Exception as e:
                L(f"drain_stderr err: {e}")

        self._reader_tasks = [
            asyncio.create_task(read_stdout()),
            asyncio.create_task(drain_stderr()),
        ]

    async def _spawn_worker(self):
        """Spawn the persistent streamable-HTTP worker subprocess."""
        L(f"Spawning streamable worker (env keys: {len(self.env)})")
        proc = await asyncio.create_subprocess_exec(
            *self.cmd_args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=self.env,
            cwd=str(Path(__file__).parent),
        )
        L(f"Worker PID={proc.pid}")
        proc.stdout._limit = 2**24
        proc.stderr._limit = 2**24

        self.worker_proc = proc
        # Create ready event before starting readers so drain_stderr can set it
        self._ready_event = asyncio.Event()
        self._start_readers(proc)

        try:
            await asyncio.wait_for(self._ready_event.wait(), timeout=10)  # SSD load is fast
            L("Worker ready signal received")
        except asyncio.TimeoutError:
            L("WARN: Worker ready signal timed out (may still be OK)")

        return proc

    async def ensure_worker(self):
        """Ensure the persistent worker is alive; respawn if dead.

        Uses spawn guard lock with timeout to prevent livelock when multiple
        requests arrive concurrently after a crash. If lock can't be acquired
        within 10s, raises RuntimeError so caller returns HTTP 503.
        """
        need_spawn = False
        if not self.worker_proc or self.worker_proc.returncode is not None:
            rc = self.worker_proc.returncode if self.worker_proc else 'None'
            L(f"Worker dead (rc={rc}), respawning")
            need_spawn = True

        if need_spawn:
            # Spawn guard: acquire lock with timeout to prevent livelock
            try:
                await asyncio.wait_for(self._spawn_lock.acquire(), timeout=10)
            except asyncio.TimeoutError:
                L("ERROR: Spawn guard timeout — another request is respawning, aborting")
                raise RuntimeError("Worker respawn in progress (timeout)") from None
            except asyncio.CancelledError:
                # HTTP client disconnected while waiting for lock
                L("WARN: ensure_worker cancelled during spawn lock wait")
                raise

            try:
                # Double-check: another request may have already spawned
                if self.worker_proc and self.worker_proc.returncode is None:
                    L("Another request already respawned worker, reusing")
                    return self.worker_proc

                # Kill old worker reliably
                await self._kill_process(self.worker_proc)
                # Cancel old tasks and clear state
                for t in self._reader_tasks:
                    t.cancel()
                # Reject any pending futures on the dead worker
                for rid, fut in self._pending.items():
                    if not fut.done():
                        fut.set_exception(RuntimeError("Worker crashed"))
                self._pending.clear()
                self.worker_ready.clear()

                self._total_spawns += 1
                L(f"Spawn #{self._total_spawns}")
                proc = await self._spawn_worker()
                return proc
            finally:
                self._spawn_lock.release()
        else:
            L("Existing worker alive, reusing")
            return self.worker_proc

    async def send_and_wait(self, json_msg, timeout=300):
        """Send JSON-RPC to worker and wait for matching id response."""
        proc = self.worker_proc
        if not proc or proc.returncode is not None:
            raise RuntimeError("Worker subprocess not alive")

        rid = json_msg.get("id", 0)
        fut = asyncio.Future()
        self._pending[rid] = fut

        line = json.dumps(json_msg, separators=(',',':')) + "\n"
        proc.stdin.write(line.encode("utf-8"))
        await proc.stdin.drain()
        L(f"WK_SEND id={rid} method={json_msg.get('method','?')}")

        try:
            resp = await asyncio.wait_for(fut, timeout=timeout)
        except asyncio.TimeoutError:
            self._pending.pop(rid, None)
            raise
        return resp

    async def cleanup_all(self):
        """Clean up worker and all reader tasks."""
        L("cleanup_all starting")
        # Reject pending futures
        for rid, fut in self._pending.items():
            if not fut.done():
                fut.set_exception(RuntimeError("Bridge shutting down"))
        self._pending.clear()
        # Cancel readers
        for t in self._reader_tasks:
            t.cancel()
        # Kill worker
        await self._kill_process(self.worker_proc)
        L("cleanup_all done")


async def handle_get_mcp(request, proxy):
    L("GET /mcp received")
    try:
        sid, sess = await proxy.create_session()
    except Exception as e:
        import traceback as tb
        trace = "".join(tb.format_exception(type(e), e, e.__traceback__))[:500]
        L(f"CREATE SESSION FAILED:\n{trace}")
        return web.Response(status=500, body=str(e).encode())

    msg_path = f"/messages/?session_id={sid}"
    L(f"Preparing response for {sid}")
    response = web.StreamResponse(
        status=200,
        headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache", "Connection": "keep-alive"},
    )
    await response.prepare(request)
    await response.write(f"event: endpoint\r\ndata: {msg_path}\r\n\r\n".encode())
    L("endpoint event sent")

    try:
        while True:
            if sess["proc"].returncode is not None:
                rc = sess["proc"].returncode
                L(f"Proc exited rc={rc}, closing stream")
                break
            while not sess["resp_queue"].empty():
                try:
                    msg = sess["resp_queue"].get_nowait()
                except asyncio.QueueEmpty:
                    break
                data_json = json.dumps(msg, ensure_ascii=False, default=str, separators=(',',':'))
                # SSE: each line must be a separate "data:" frame; join with \n restores content
                event = f"event: message\r\ndata: {data_json}\r\n\r\n"
                L(f"Sending response via SSE (len={len(data_json)})")
                await response.write(event.encode("utf-8"))
            try:
                msg = await asyncio.wait_for(sess["resp_queue"].get(), timeout=5)
                data_json = json.dumps(msg, ensure_ascii=False, default=str, separators=(',',':'))
                event = f"event: message\r\ndata: {data_json}\r\n\r\n"
                L(f"Sending response via SSE (queued, len={len(data_json)})")
                await response.write(event.encode("utf-8"))
            except asyncio.TimeoutError:
                try:
                    await response.write(b": keepalive\r\n\r\n")
                except (ConnectionResetError, ConnectionError):
                    break
    except Exception as e:
        L(f"SSE loop err: {e}")
    finally:
        await proxy.cleanup_session(sid)


async def handle_post_messages(request, proxy):
    session_id = request.query.get("session_id", "") or ""
    if not session_id or session_id not in proxy.sessions:
        return web.json_response({"error": "invalid session"}, status=400)
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "bad JSON"}, status=400)

    method = body.get("method", "?")
    L(f"POST {session_id[:8]}.. m={method}")
    await proxy.write_request(session_id, body)
    return web.Response(status=202, body=b"OK\n")


async def handle_health(request):
    return web.json_response({"status": "ok", "type": "sse-bridge"})


@web.middleware
async def cors_middleware(request, handler):
    """CORS middleware for browser-based MCP clients.

    Catches BaseException (not just Exception) to handle CancelledError,
    SystemExit etc. that would otherwise escape and show aiohttp's default 500 page.
    """
    with open("bridge_debug.log", "a") as _dbg:
        _dbg.write(f"[CORSMW] ENTER method={request.method} path={request.path}\n")
    resp = None
    try:
        if request.method == 'OPTIONS':
            resp = web.Response(status=204)
        else:
            with open("bridge_debug.log", "a") as _dbg:
                _dbg.write("[CORSMW] About to await handler(request)\n")
            resp = await handler(request)
            with open("bridge_debug.log", "a") as _dbg:
                _dbg.write(f"[CORSMW] Handler returned, type={type(resp).__name__}\n")
    except BaseException as ex:
        L(f"CORSMW ERR on {request.path}: {type(ex).__name__}: {ex}")
        import traceback as _tb
        trace = "".join(_tb.format_exception(type(ex), ex, ex.__traceback__))
        for line in trace.split('\n')[:20]:
            L(f"  TRACE: {line}")
        resp = web.Response(status=500, text=str(ex))

    if resp and hasattr(resp, 'headers'):
        resp.headers['Access-Control-Allow-Origin'] = '*'
        resp.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
        resp.headers['Access-Control-Allow-Headers'] = 'Content-Type, Accept, Authorization, Mcp-Session-Id'
        resp.headers['Access-Control-Max-Age'] = '86400'
    return resp


def parse_args():
    port = int(os.environ.get("MCP_PORT", "31100"))
    script_dir = Path(__file__).parent
    cmd_str = os.environ.get(
        "BRIDGE_CMD",
        str(script_dir / "python_embeded" / "python.exe") + " -u " + str(script_dir / "f_mcp_server.py"),
    )
    for i in range(1, len(sys.argv)):
        arg = sys.argv[i]
        if arg == "--port" and i + 1 < len(sys.argv):
            port = int(sys.argv[i + 1])
        elif arg == "--cmd" and i + 1 < len(sys.argv):
            cmd_str = sys.argv[i + 1]
    return port, cmd_str.split()


async def handle_post_mcp(request, proxy):
    """Streamable HTTP handler for POST /mcp.

    Uses a single persistent worker subprocess for all requests.
    Response correlation via JSON-RPC id matching (not queue-based).
    """
    with open("bridge_debug.log", "a") as _dbg:
        _dbg.write(f"\n[DEBUG] handle_post_mcp ENTER ct={request.content_type}\n")
    content_type = request.content_type or ""
    L(f"POST /mcp received (ct: {content_type})")

    if 'json' not in content_type and 'application/json' not in content_type:
        return web.Response(status=400, body=b"Content-Type must be application/json")

    try:
        body = await request.json()
    except Exception as e:
        L(f"JSON parse error: {e}")
        # Try raw body for debugging
        raw = await request.text() if not request.can_read_body else "already consumed"
        L(f"Raw body: {raw[:300]}")
        return web.json_response({"error": f"bad JSON: {e}"}, status=400)

    method = body.get("method", "")
    req_id = body.get("id")
    L(f"POST /mcp method={method} id={req_id}")

    # Ensure worker is alive (with spawn guard timeout → HTTP 503)
    try:
        await proxy.ensure_worker()
    except RuntimeError as e:
        L(f"ensure_worker FAIL (spawn guard): {e}")
        return web.json_response({"error": str(e)}, status=503)
    except Exception as e:
        L(f"ensure_worker FAIL: {e}")
        return web.json_response({"error": str(e)}, status=500)

    if method == "initialize":
        try:
            # Shield protects worker pipe from HTTP client disconnect cancel signal
            resp = await asyncio.shield(proxy.send_and_wait(body, timeout=300))
        except asyncio.TimeoutError:
            L("Init TIMEOUT")
            return web.json_response({"error": "timeout waiting for model load"}, status=504)
        except RuntimeError as e:
            L(f"Worker dead: {e}")
            return web.json_response({"error": str(e)}, status=503)

        proxy.worker_ready.set()

        sid = uuid.uuid4().hex  # Generate session ID for client
        L(f"Init OK id={req_id}, session={sid[:8]}")
        return web.json_response(resp, headers={"Mcp-Session-Id": sid})

    elif method == "notifications/initialized":
        # Fire-and-forget — notifications don't expect a response
        proc = proxy.worker_proc
        if proc and proc.returncode is None:
            line = json.dumps(body, separators=(',',':')) + "\n"
            try:
                proc.stdin.write(line.encode("utf-8"))
                await proc.stdin.drain()
            except Exception as e:
                L(f"notification send error (non-fatal): {e}")
        return web.Response(status=202)

    else:
        # stop_generation writes a signal file that _run_generation_sync polls every 0.2s
        if method == "tools/call":
            tool_name = (body.get("params") or {}).get("name", "")
            if tool_name == "stop_generation":
                try:
                    # Write signal file so generation polling loop can detect it
                    _signal_path = os.path.join(os.environ.get('FOOOCUS_ROOT', ''), 'Fooocus', '.mcp_stop_signal')
                    with open(_signal_path, 'w') as f:
                        f.write("STOP")
                except Exception as e:
                    L(f"stop_generation signal file write error: {e}")
                return web.json_response(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps({"status": "stopped"})}]}},
                    status=200)

        # tools/call (non-stop), etc.
        try:
            resp = await asyncio.shield(proxy.send_and_wait(body, timeout=300))
        except asyncio.TimeoutError:
            L(f"Request TIMEOUT id={req_id}")
            return web.json_response(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "timeout"}},
                status=504)
        except asyncio.CancelledError:
            L(f"Request CANCELLED (HTTP client disconnected) id={req_id}")
            raise  # Re-raise to let aiohttp clean up connection
        except RuntimeError as e:
            L(f"Worker dead: {e}")
            return web.json_response({"error": str(e)}, status=503)
        except Exception as e:
            # Catch-all for unhandled exceptions (BrokenPipeError, OSError, etc.)
            import traceback as _tb
            trace = "".join(_tb.format_exception(type(e), e, e.__traceback__))[:1000]
            L(f"Unhandled error in handle_post_mcp: {type(e).__name__}: {e}\n{trace}")
            return web.json_response(
                {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": f"{type(e).__name__}: {str(e)[:200]}"}})

        sid = request.headers.get("Mcp-Session-Id", "") or uuid.uuid4().hex[:16]
        try:
            L(f"Response OK id={req_id} len={len(json.dumps(resp))}")
        except BaseException:
            pass  # Don't let logging crash the response
        return web.json_response(resp, headers={"Mcp-Session-Id": sid})


async def main():
    port, cmd_args = parse_args()
    proxy = SessionProxy(
        cmd_args=cmd_args,
        env={"CUDA_VISIBLE_DEVICES": "0", "MCP_MODE": "bridge"},
    )

    app = web.Application(middlewares=[cors_middleware])

    # Validate handlers are callable at startup
    with open("bridge_debug.log", "a") as f:
        f.write(f"[STARTUP] handle_post_mcp type={type(handle_post_mcp).__name__} callable={callable(handle_post_mcp)}\n")
        f.write(f"[STARTUP] proxy type={type(proxy).__name__}\n")

    # Async wrapper instead of lambda (aiohttp 3.8 compatibility)
    async def _post_mcp(request):
        try:
            with open("bridge_debug.log", "a") as f:
                f.write("[_POST_MCP] ENTER\n")
            return await handle_post_mcp(request, proxy)
        except BaseException as e:
            with open("bridge_debug.log", "a") as f:
                import traceback; f.write(f"[_POST_MCP] ERR {type(e).__name__}: {e}\n{traceback.format_exc()[:500]}\n")
            raise

    async def _get_mcp(request):
        return await handle_get_mcp(request, proxy)

    app.router.add_get("/mcp", _get_mcp)
    app.router.add_post("/mcp", _post_mcp)
    app.router.add_post("/messages/", lambda r: handle_post_messages(r, proxy))
    app.router.add_post("/messages/{sid}", lambda r: handle_post_messages(r, proxy))
    app.router.add_get("/health", handle_health)

    L(f"Starting on port {port}")
    L(f"CMD: {' '.join(cmd_args)}")

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()

    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        await proxy.cleanup_all()
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
