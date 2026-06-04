"""Safe process cleanup for Fooocus MCP Server.

Kills ONLY processes from python_embeded to avoid collateral damage to Docker Desktop, WSL2, etc.
"""
import psutil
import os
import sys

EMBEDDED_KEYWORD = "python_embeded"
FOOOCUS_DIR = os.getcwd()  # Must be run from Fooocus root directory


def safely_terminate_fooocus_workers():
    """Identifies and kills ONLY Python processes from python_embeded."""
    killed = 0
    for proc in psutil.process_iter(['pid', 'name', 'exe']):
        try:
            name = proc.info['name']
            exe = proc.info['exe']
            if name and 'python' in name.lower() and exe and EMBEDDED_KEYWORD.lower() in exe.lower():
                print(f"[SAFE-KILL] Terminating PID {proc.info['pid']} at: {exe}")
                proc.kill()
                killed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    # Also clean up orphaned powershell processes that launched Fooocus bridge
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            name = proc.info['name']
            cmdline = proc.info['cmdline']
            if name and 'powershell' in name.lower() and cmdline:
                cmd_str = ' '.join(cmdline).lower()
                if 'f_sse_bridge' in cmd_str or 'f_mcp_server' in cmd_str:
                    print(f"[SAFE-KILL] Terminating launcher PID {proc.info['pid']}: {' '.join(cmdline[:3])}")
                    proc.kill()
                    killed += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue

    if killed:
        # Wait for processes to actually terminate
        psutil.wait_procs(
            [p for p in psutil.process_iter(['pid']) if 'python' in str(p.info.get('name', ''))],
            timeout=3, callback=lambda p: None
        )
    print(f"[SAFE-KILL] Done. Terminated {killed} Fooocus-related process(es).")
    return killed


def check_docker_health():
    """Verify Docker Desktop is still operational after cleanup."""
    try:
        import subprocess as sp
        result = sp.run(['docker', 'info'], capture_output=True, timeout=10)
        if result.returncode == 0:
            print("[INFRA] Docker Desktop is healthy")
        else:
            print(f"[INFRA-WARN] Docker returned code {result.returncode}")
    except FileNotFoundError:
        print("[INFRA] Docker not found (not installed)")
    except Exception as e:
        print(f"[INFRA-WARN] Docker health check failed: {e}")


if __name__ == '__main__':
    n = safely_terminate_fooocus_workers()
    check_docker_health()
    sys.exit(0 if n >= 0 else 1)
