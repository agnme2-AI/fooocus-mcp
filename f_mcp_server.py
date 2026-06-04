"""
Fooocus MCP Server toX Direct Worker Integration
================================================
Runs inside Fooocus's embedded Python environment.
Directly imports Fooocus modules to build and dispatch generation tasks,
bypassing Gradio/HTTP entirely.

Usage (from H:\VS\OCR_qwen\HR_Auto\goose_sandbox\Fooocus):
    .\python_embeded\python.exe -u f_mcp_server.py

Transport: stdio (default for opencode agent MCP)
"""

import sys
import os
import json
import base64
import time
import asyncio
from pathlib import Path

import codecs
import builtins as _builtins

class _StdoutRedirector:
    def write(self, s):
        sys.stderr.write(s)
        sys.stderr.flush()
    def flush(self):
        sys.stderr.flush()

FOOOCUS_ROOT = Path(__file__).parent / "Fooocus"
os.chdir(str(FOOOCUS_ROOT))  # config.txt is loaded relative to CWD
if str(FOOOCUS_ROOT) not in sys.path:
    sys.path.insert(0, str(FOOOCUS_ROOT))

# Redirect stdout AND patch print() before importing Fooocus modules
_original_stdout = sys.stdout
sys.stdout = _StdoutRedirector()

_original_print = _builtins.print
def _stderr_print(*args, **kwargs):
    kwargs['file'] = sys.stderr  # Force all print to stderr
    return _original_print(*args, **kwargs)
_builtins.print = _stderr_print

import shared
import modules.config as config
import modules.flags as flags
import args_manager
import modules.async_worker as worker


# towtowtow MCP Server Setup towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow

from mcp.server import Server
from mcp.types import Tool, TextContent, ImageContent, EmbeddedResource, Resource
import mcp.types as types


server = Server("fooocus-mcp")


def _build_task_args(
    prompt: str = "",
    negative_prompt: str = "",
    style_selections=None,
    performance_selection="Quality",
    aspect_ratios_selection="1024 to 1024",
    image_number=1,
    output_format="png",
    image_seed=0,
    seed_random=True,
    sharpness=2.0,
    guidance_scale=7.0,

    # towtow NEW: Model params towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow
    base_model=None,
    refiner_model=None,
    refiner_switch=0.8,

    # towtow NEW: LoRA (5 slots) towtowtowtowtowtowtowtowtowtowtowtowtowtow
    loras=None,  # [{"name": "xxx.safetensors", "weight": 0.8}, ...]

    # towtow NEW: Sampler & Scheduler towtowtowtowtowtowtowtowtow
    sampler_name=None,
    scheduler_name=None,

    # towtow NEW: Clip Skip / Adaptive CFG towtowtowtow
    clip_skip=1,
    adaptive_cfg=4.5,

    # towtow NEW: FreeU towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow
    freeu_enabled=False,
    freeu_b1=1.01,
    freeu_b2=1.02,
    freeu_s1=0.99,
    freeu_s2=0.95,

    # towtow NEW: Image-to-Image / UOV towtowtowtowtowtowtowtow
    i2i_input_image=None,      # base64 or file path of input image
    i2i_method="Disabled",     # Disabled / Vary (Subtle) / Vary (Strong) / Upscale (1.5x) / Upscale (2x) / Upscale (Fast 2x)

    # towtow NEW: Inpaint / Outpaint towtowtowtowtowtowtowtowtowtow
    inpaint_input_image=None,  # base64 or file path
    inpaint_mask_image=None,   # base64 or file path of mask
    inpaint_additional_prompt="",
    outpaint_selections=None,  # ["left", "right", "top"] etc.

    # towtow NEW: ControlNet Image Prompt towtowtowtowtow
    image_prompts=None,        # [{"image": "...", "weight": 0.6, "strength": 1.0, "type": "ImagePrompt"}, ...]

    # towtow NEW: Advanced towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow
    disable_preview=False,
    disable_intermediate_results=False,
    black_out_nsfw=False,
    controlnet_softness=0.25,
    canny_low_threshold=64,
    canny_high_threshold=128,
):
    """Build the full argument list matching Fooocus ctrls[1:] order."""
    if style_selections is None:
        style_selections = []
    if loras is None:
        loras = []
    if outpaint_selections is None:
        outpaint_selections = []
    if image_prompts is None:
        image_prompts = []

    base_model_name = base_model or config.default_base_model_name
    refiner_model_name = refiner_model or "None"

    # Parse aspect ratio for width/height
    w, h = 1024, 1024
    try:
        parts = aspect_ratios_selection.replace("to", "*").replace("*", "x").split("x")
        w = int(parts[0].strip())
        h = int(parts[1].strip())
    except Exception:
        pass

    # Convert to Fooocus format: "W to H" (must use to, no spaces around it)
    aspect_ratios_selection = f"{w}\u00d7{h}"

    args = []

    # Core params (ctrls[1:])
    args.append(False)                          # generate_image_grid
    args.append(prompt)
    args.append(negative_prompt)
    args.append(style_selections)
    args.append(performance_selection)
    args.append(aspect_ratios_selection)
    args.append(image_number)
    args.append(output_format)

    seed_val = 0 if seed_random else int(image_seed)
    args.append(str(seed_val))                  # image_seed (string in textbox)
    args.append(False)                          # read_wildcards_in_order
    args.append(sharpness)
    args.append(guidance_scale)

    # Model params (NEW: configurable base + refiner)
    args.append(base_model_name)                # base_model_name
    args.append(refiner_model_name)             # refiner_model_name
    args.append(float(refiner_switch))          # refiner_switch

    # LoRA slots (5 to 3 = 15) toX NEW: configurable from loras list
    for i in range(5):
        if i < len(loras):
            lora_entry = loras[i]
            args.extend([True, lora_entry.get("name", "None"), float(lora_entry.get("weight", 1.0))])
        else:
            args.extend([True, "None", 1.0])

    # Image input tab controls toX NEW: I2I/UOV support
    has_i2i = i2i_input_image is not None and i2i_method != "Disabled"
    args.append(has_i2i)                        # input_image_checkbox
    args.append("uov")                          # current_tab
    args.append(i2i_method)                     # uov_method
    args.append(i2i_input_image)                # uov_input_image

    # Inpaint toX NEW: configurable inpaint/outpaint
    args.append(outpaint_selections)            # outpaint_selections
    args.append(inpaint_input_image)             # inpaint_input_image
    args.append(inpaint_additional_prompt)       # inpaint_additional_prompt
    args.append(inpaint_mask_image)              # inpaint_mask_image

    # Preview/NSFW toX NEW: configurable flags
    args.append(disable_preview)                 # disable_preview
    args.append(disable_intermediate_results)    # disable_intermediate_results
    args.append(not seed_random)                # disable_seed_increment
    args.append(black_out_nsfw)                  # black_out_nsfw

    # Advanced params toX NEW: configurable adaptive_cfg, clip_skip, sampler, scheduler
    args.extend([1.5, 0.8, 0.3])               # adm scalers
    args.append(float(adaptive_cfg))             # adaptive_cfg (NEW)
    args.append(int(clip_skip))                  # clip_skip (NEW)
    args.append(sampler_name or "dpmpp_2m")      # sampler_name (NEW)
    args.append(scheduler_name or "karras")      # scheduler_name (NEW)
    args.append("Default (model)")              # vae_name

    # Override params
    args.extend([-1, -1, -1, -1, -1])          # overwrite_*
    args.append(-1)                             # overwrite_upscale_strength

    # Mixing / ControlNet toX NEW: configurable canny thresholds + softness
    args.extend([False, False, False, False])   # mixing/debug flags
    args.extend([int(canny_low_threshold), int(canny_high_threshold)])  # canny (NEW)
    args.append("joint")                        # refiner_swap_method
    args.append(float(controlnet_softness))     # controlnet_softness (NEW)

    # FreeU toX NEW: configurable enabled + 4 params
    args.extend([bool(freeu_enabled), float(freeu_b1), float(freeu_b2), float(freeu_s1), float(freeu_s2)])

    # Inpaint controls (8)
    args.extend([False, False, "None", 1.0, 0.618, False, False, 0])

    # Save options (3) toX conditional on disable_image_log / disable_metadata
    if not getattr(args_manager.args, 'disable_image_log', False):
        args.append(False)                      # save_final_enhanced_image_only
    if not getattr(args_manager.args, 'disable_metadata', True):
        args.extend([True, "fooocus"])          # save_metadata + scheme

    # ControlNet Image Prompt slots (4 to 4 = 16) toX NEW: configurable from image_prompts list
    for i in range(4):
        if i < len(image_prompts):
            ip = image_prompts[i]
            args.extend([ip.get("image", None), float(ip.get("weight", 0.6)), float(ip.get("strength", 1.0)), ip.get("type", "ImagePrompt")])
        else:
            args.extend([None, 0.6, 1.0, "ImagePrompt"])

    # Debug / Enhance controls (8)
    args.extend([False, 0, False, None, False])
    args.append("Disabled")                     # enhance_uov_method
    args.append("Before First Enhancement")     # processing_order
    args.append("Original Prompts")             # prompt_type

    # Enhance tabs (3 to 16 = 48)
    for _ in range(3):
        args.extend([
            False, "", "", "", "u2net", "full", "vit_b",
            0.25, 0.3, 0, False, "v2.6", 1.0, 0.618, 0, False,
        ])

    return args


def _run_generation_sync(task_args, timeout_secs=300.0):
    """Run generation in a thread (non-async)."""
    # Write absolute path marker IMMEDIATELY to verify function entry
    try:
        with open("H:/VS/OCR_qwen/HR_Auto/goose_sandbox/Fooocus/gen_crash.log", "a") as _fa:
            _fa.write(f"{time.time()}: run_gen_sync_enter thread={__import__('threading').current_thread().name}\n"); _fa.flush()
    except Exception as _e:
        try:
            with open("H:/VS/OCR_qwen/HR_Auto/goose_sandbox/Fooocus/gen_crash.log", "a") as _fa:
                _fa.write(f"{time.time()}: run_gen_sync_enter FAILED {_e}\n"); _fa.flush()
        except Exception:
            pass

    _is_bridge = os.environ.get('MCP_MODE') == 'bridge'
    _stop_signal_file = str(FOOOCUS_ROOT / ".mcp_stop_signal")

    # Write crash marker to disk so we can diagnose if process dies mid-flight
    def _write_marker(msg):
        try:
            with open(str(FOOOCUS_ROOT / "gen_crash.log"), "a") as f:
                f.write(f"{time.time()}: {msg}\n")
                f.flush()
        except Exception:
            pass

    import io as _io
    _gen_saved_stdout = sys.stdout  # Save exact object for precise restoration in finally
    if not _is_bridge:
        sys.stdout = _io.StringIO()
    else:
        # Bridge mode: suppress Fooocus prints during generation to keep pipe clean.
        sys.stdout = _io.StringIO()

    task = worker.AsyncTask(args=task_args)
    if len(task.args) == 0:
        sys.stdout = _gen_saved_stdout  # Restore before early return
        return {"status": "error", "message": "Empty task args."}

    _write_marker("gen_task_created")
    sys.stderr.write(f"[MCP] Task created, prompt={task.prompt[:50]}\n")
    sys.stderr.flush()

    import ldm_patched.modules.model_management as model_management
    with model_management.interrupt_processing_mutex:
        model_management.interrupt_processing = False

    worker.async_tasks.append(task)
    _write_marker("gen_task_queued")
    sys.stderr.write(f"[MCP] Task added to queue, len={len(worker.async_tasks)}\n")
    sys.stderr.flush()

    start_time = time.time()

    # Snapshot existing files before generation for diff-based fallback
    _pre_gen_files = set()
    import glob as _glob_snap
    out_base_snap = str(FOOOCUS_ROOT / "outputs")
    for _ext in ["*.png", "*.jpg", "*.jpeg", "*.webp"]:
        _pre_gen_files.update(_glob_snap.glob(os.path.join(out_base_snap, "**", _ext), recursive=True))

    try:
        poll_count = 0
        # Use a temp file as interrupt signal since stdin select doesn't work on Windows pipes
        _stop_signal_file = str(FOOOCUS_ROOT / ".mcp_stop_signal")
        def _check_stop_signal():
            """Check if stop_generation was called via signal file."""
            try:
                if os.path.exists(_stop_signal_file):
                    with open(_stop_signal_file, 'r') as f:
                        content = f.read().strip()
                    if content == "STOP":
                        os.remove(_stop_signal_file)  # Consume signal
                        return True
            except Exception:
                pass
            return False

        while time.time() - start_time < timeout_secs:
                    # Check if stop_generation was called (via signal file or interrupt flag)
            stopped_by_signal = _check_stop_signal()
            with model_management.interrupt_processing_mutex:
                interrupted = bool(model_management.interrupt_processing) or stopped_by_signal

            if interrupted:
                with model_management.interrupt_processing_mutex:
                    model_management.interrupt_processing = False
                elapsed_stop = time.time() - start_time
                sys.stderr.write(f"[MCP] INTERRUPTED at poll #{poll_count} (elapsed={elapsed_stop:.1f}s)\n")
                sys.stderr.flush()
                return json.dumps({"status": "stopped", "message": f"Generation stopped by user after {elapsed_stop:.1f}s"}, indent=2)

            time.sleep(0.2)
            poll_count += 1
            if poll_count % 50 == 0:
                _write_marker(f"gen_polling elapsed={time.time()-start_time:.1f}s yields={len(task.yields)}")
            if len(task.yields) > 0:
                _write_marker("gen_yield_received")
                flag, product = task.yields.pop(0)
                sys.stderr.write(f"[MCP] Task yields: {flag}\n")
                sys.stderr.flush()

                if flag == "finish":
                    elapsed = time.time() - start_time
                    sys.stderr.write(f"[MCP] FINISH product type={type(product).__name__}, len={len(product) if hasattr(product, '__len__') else 'N/A'}\n")
                    sys.stderr.flush()

                    # Collect image paths from product AND fallback to scanning output directory
                    img_paths = []

                    # Try to extract paths from product
                    for item in (product if isinstance(product, list) else [product]):
                        if isinstance(item, str):
                            p = item
                        elif isinstance(item, dict):
                            p = str(item.get("filename", item.get("path", "")))
                        else:
                            continue
                        if p and "fooocus_temp" not in p and "\\temp\\" not in p:
                            img_paths.append(p)

                    # Fallback: scan output directory >>> diff files before vs after generation
                    if not img_paths:
                        import glob as _glob
                        out_base = str(FOOOCUS_ROOT / "outputs")
                        sys.stderr.write(f"[MCP] Async Polling Watcher start (base={out_base})\n")
                        
                        # Fast polling loop: 100ms interval, max 3 seconds total.
                        # Waits for daemon thread to write new image files to disk.
                        img_paths = []
                        for _poll in range(30):
                            all_imgs = []
                            for ext in ["*.png", "*.jpg", "*.jpeg", "*.webp"]:
                                all_imgs.extend(_glob.glob(os.path.join(out_base, "**", ext), recursive=True))
                            
                            new_files = []
                            now = time.time()
                            for fp in all_imgs:
                                mt = os.path.getmtime(fp)
                                is_new = fp not in _pre_gen_files and (now - mt) < 300
                                if is_new:
                                    new_files.append((mt, fp))
                            
                            # Check all new files have non-zero size (write complete)
                            if new_files and all(os.path.getsize(fp) > 0 for _, fp in new_files):
                                img_paths = [fp for _, fp in sorted(new_files)]
                                sys.stderr.write(f"[MCP] Polling OK: {len(img_paths)} image(s) found at poll #{_poll+1}\n")
                                break
                            
                            if _poll == 0 or (_poll + 1) % 10 == 0:
                                sys.stderr.write(f"[MCP] Poll #{_poll+1}: pre={len(_pre_gen_files)}, post={len(all_imgs)}, new={len(new_files)}\n")
                            time.sleep(0.1)
                        
                        if not img_paths:
                            sys.stderr.write(f"[MCP] Fallback: poll exhausted (pre={len(_pre_gen_files)}), picking newest\n")

                    sys.stderr.write(f"[MCP] Collected {len(img_paths)} image paths\n")
                    
                    images = []
                    _is_bridge_mode = os.environ.get('MCP_MODE') == 'bridge'
                    for img_path in img_paths:
                        sys.stderr.write(f"[MCP] Image path: {img_path[:200]}\n")
                        ext = Path(img_path).suffix.lstrip(".")
                        b64_data = ""
                        # Skip base64 encoding in bridge mode to keep pipe traffic small
                        if not _is_bridge_mode:
                            try:
                                with open(img_path, "rb") as f:
                                    raw = f.read()
                                    b64_data = base64.b64encode(raw).decode("ascii")
                            except Exception:
                                pass
                        mime_map = {"png": "image/png", "jpeg": "image/jpeg", "jpg": "image/jpeg", "webp": "image/webp"}
                        images.append({
                            "path": img_path,
                            "format": ext,
                            "mime": mime_map.get(ext.lower(), f"image/{ext}"),
                            "has_base64": bool(b64_data),
                            "base64": b64_data if not _is_bridge_mode else None,
                        })

                    return {
                        "status": "success",
                        "images": images,
                        "elapsed_seconds": round(elapsed, 1),
                    }
    finally:
        # Clean up stop signal file
        try:
            if os.path.exists(_stop_signal_file):
                os.remove(_stop_signal_file)
        except Exception:
            pass

        # Restore EXACT same stdout object that was active before generation started.
        # This is critical for bridge mode: _resp() uses sys.stdout.write(), and the
        # dispatch loop's sys.stdout points to fd 1 (pipe to bridge). Creating a new
        # os.dup(1) would create fd 3/4/5... causing responses to go to wrong pipe.
        try:
            sys.stdout = _gen_saved_stdout
        except Exception:
            pass  # Non-fatal — stderr logging still works

    return {"status": "error", "message": f"Timeout after {timeout_secs}s"}


def _generate_image_sync(args_dict):
    """Sync version of generate_image for direct dispatch (no asyncio)."""
    try:
        prompt = args_dict.get("prompt", "")
        if not prompt or not prompt.strip():
            return json.dumps({"status": "error", "message": "Prompt is required."}, indent=2, ensure_ascii=False)

        # AI-02: Validate arguments before passing to Fooocus core (bridge path)
        validated_args, validation_err = _validate_generate_args(args_dict)
        if validation_err:
            return validation_err
        args_dict = validated_args

        style_raw = args_dict.get("style_selections")
        style_list = [s.strip() for s in style_raw.split(",")] if style_raw else []

        loras_raw = args_dict.get("loras", [])
        if isinstance(loras_raw, str):
            try:
                import json as _json
                loras_raw = _json.loads(loras_raw)
            except Exception:
                loras_raw = []

        i2i_input_image = args_dict.get("i2i_input_image")
        inpaint_input_image = args_dict.get("inpaint_input_image")
        inpaint_mask_image = args_dict.get("inpaint_mask_image")
        if not inpaint_input_image and not inpaint_mask_image:
            inpaint_additional_prompt = ""
        else:
            inpaint_additional_prompt = args_dict.get("inpaint_additional_prompt", "")

        task_args = _build_task_args(
            prompt=prompt,
            negative_prompt=args_dict.get("negative_prompt", ""),
            style_selections=style_list,
            performance_selection=args_dict.get("performance_selection", "Quality"),
            aspect_ratios_selection=args_dict.get("aspect_ratios_selection", "1024 to 1024"),
            image_number=int(args_dict.get("image_number", 1)),
            output_format=args_dict.get("output_format", "png"),
            image_seed=int(args_dict.get("seed", 0)),
            seed_random=bool(args_dict.get("seed_random", True)),
            sharpness=float(args_dict.get("sharpness", 2.0)),
            guidance_scale=float(args_dict.get("guidance_scale", 7.0)),
            base_model=args_dict.get("base_model"),
            refiner_model=args_dict.get("refiner_model"),
            refiner_switch=float(args_dict.get("refiner_switch", 0.8)),
            loras=[{"name": l["name"], "weight": float(l["weight"])} for l in (loras_raw or [])],
            sampler_name=args_dict.get("sampler_name"),
            scheduler_name=args_dict.get("scheduler_name"),
            clip_skip=int(args_dict.get("clip_skip", 1)),
            adaptive_cfg=float(args_dict.get("adaptive_cfg", 4.5)),
            freeu_enabled=bool(args_dict.get("freeu_enabled", False)),
            freeu_b1=float(args_dict.get("freeu_b1", 1.01)),
            freeu_b2=float(args_dict.get("freeu_b2", 1.02)),
            freeu_s1=float(args_dict.get("freeu_s1", 0.99)),
            freeu_s2=float(args_dict.get("freeu_s2", 0.95)),
            i2i_input_image=i2i_input_image,
            i2i_method=args_dict.get("i2i_method", "Disabled"),
            inpaint_input_image=inpaint_input_image,
            inpaint_mask_image=inpaint_mask_image,
            inpaint_additional_prompt=inpaint_additional_prompt,
            outpaint_selections=args_dict.get("outpaint_selections", []),
            image_prompts=[{
                "image": ip.get("image"),
                "weight": float(ip.get("weight", 0.6)),
                "strength": float(ip.get("strength", 1.0)),
                "type": ip.get("type", "ImagePrompt"),
            } for ip in (args_dict.get("image_prompts") or [])],
            disable_preview=bool(args_dict.get("disable_preview", False)),
            disable_intermediate_results=bool(args_dict.get("disable_intermediate_results", False)),
            black_out_nsfw=bool(args_dict.get("black_out_nsfw", False)),
            controlnet_softness=float(args_dict.get("controlnet_softness", 0.25)),
            canny_low_threshold=int(args_dict.get("canny_low_threshold", 64)),
            canny_high_threshold=int(args_dict.get("canny_high_threshold", 128)),
        )

        _is_bridge = os.environ.get('MCP_MODE') == 'bridge'
        result = _run_generation_sync(task_args)
        if _is_bridge:
            return json.dumps(result, separators=(',',':'), ensure_ascii=False)
        return json.dumps(result, indent=2, ensure_ascii=False)

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        sys.stderr.write(f"[MCP] generate_image_sync EXCEPTION: {e}\n{tb[:500]}\n")
        sys.stderr.flush()
        return json.dumps({"status": "error", "message": str(e), "traceback": tb[:500]}, indent=2)


# towtow AI-01/AI-02: Validation & i2i base64 helpers towtowtowtowtowtowtowtowtowtowtowtowtow

def _mcp_error(code, message, parameter=None, received_value=None, valid_values_sample=None):
    """Return structured error JSON for MCP response."""
    err = {"status": "error", "code": code, "message": message}
    if parameter is not None:
        err["parameter"] = parameter
    if received_value is not None:
        err["received_value"] = str(received_value)
    if valid_values_sample is not None:
        err["valid_values_sample"] = valid_values_sample[:10]
    return json.dumps(err, indent=2, ensure_ascii=False)


def _resolve_image_input(raw_val, label="image"):
    """AI-01: Resolve image input — base64 → temp file, or validate path.

    Returns (resolved_path_or_None, error_str_or_None).
    """
    if not raw_val:
        return None, None

    # Case 1: data URI with base64
    if isinstance(raw_val, str) and raw_val.startswith("data:image"):
        try:
            import re as _re
            m = _re.match(r"data:image/(\w+);base64,(.+)", raw_val, _re.DOTALL)
            if not m:
                return None, "Invalid base64 data URI format. Expected: data:image/png;base64,..."
            ext = m.group(1).lower()
            b64_data = m.group(2)
            # Decode base64
            import base64 as _b64
            img_bytes = _b64.b64decode(b64_data)
            if len(img_bytes) < 10:
                return None, f"Base64 data too small ({len(img_bytes)} bytes) — likely corrupted"
            # Write to temp file
            tmp_path = FOOOCUS_ROOT / ".mcp_tmp_i2i" / f"{int(time.time()*1000000)}.{ext}"
            tmp_path.parent.mkdir(exist_ok=True)
            tmp_path.write_bytes(img_bytes)
            return str(tmp_path), None
        except Exception as e:
            return None, f"Failed to decode base64 image: {str(e)[:120]}"

    # Case 2: file path — validate existence
    fp = Path(raw_val)
    if not fp.exists():
        return raw_val, _mcp_error(
            "IMAGE_FILE_NOT_FOUND",
            f"{label} file not found: {raw_val}. Provide base64 data URI (data:image/png;base64,...) or a path accessible by the server process.",
            parameter=label,
            received_value=raw_val,
        )
    if fp.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        return raw_val, _mcp_error(
            "IMAGE_UNSUPPORTED_FORMAT",
            f"{label} file format '{fp.suffix}' may not be supported. Use PNG, JPEG, or WebP.",
            parameter=label,
            received_value=raw_val,
        )
    return str(fp), None


def _validate_generate_args(args_dict):
    """AI-02: Validate generate_image arguments before passing to Fooocus core.

    Returns (validated_args_or_None, error_json_str_or_None).
    If error, returns (None, error_json_string) for immediate return.
    If OK, returns (modified_args_dict, None).
    """
    # --- Enum validation: performance_selection ---
    valid_perf = ["Quality", "Speed", "Extreme Speed", "Lightning", "Hyper-SD"]
    perf = args_dict.get("performance_selection")
    if perf and perf not in valid_perf:
        return None, _mcp_error(
            "INVALID_PERFORMANCE_MODE",
            f"Performance mode '{perf}' is invalid.",
            parameter="performance_selection",
            received_value=perf,
            valid_values_sample=valid_perf,
        )

    # --- Enum validation: output_format ---
    valid_fmts = ["png", "jpeg", "webp"]
    fmt = args_dict.get("output_format")
    if fmt and fmt not in valid_fmts:
        return None, _mcp_error(
            "INVALID_OUTPUT_FORMAT",
            f"Output format '{fmt}' is invalid.",
            parameter="output_format",
            received_value=fmt,
            valid_values_sample=valid_fmts,
        )

    # --- Range validation: image_number ---
    img_n = args_dict.get("image_number")
    if img_n is not None:
        try:
            img_n = int(img_n)
            if img_n < 1 or img_n > 8:
                return None, _mcp_error(
                    "INVALID_IMAGE_NUMBER",
                    f"image_number must be between 1 and 8.",
                    parameter="image_number",
                    received_value=args_dict["image_number"],
                )
        except (ValueError, TypeError):
            return None, _mcp_error(
                "INVALID_IMAGE_NUMBER",
                "image_number must be an integer.",
                parameter="image_number",
                received_value=args_dict["image_number"],
            )

    # --- Sampler validation (lazy load valid list) ---
    sampler = args_dict.get("sampler_name")
    if sampler:
        try:
            valid_samplers = list(flags.sampler_list) if hasattr(flags, 'sampler_list') else [
                "euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral",
                "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral",
                "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_sde",
                "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu",
                "ddim", "uni_pc", "lcm", "tcd",
            ]
            if sampler not in valid_samplers:
                return None, _mcp_error(
                    "INVALID_SAMPLER",
                    f"Sampler '{sampler}' is not available. Use get_config_info to list valid samplers.",
                    parameter="sampler_name",
                    received_value=sampler,
                    valid_values_sample=valid_samplers,
                )
        except Exception:
            pass  # Can't load sampler list — skip validation

    # --- Scheduler validation (lazy load) ---
    sched = args_dict.get("scheduler_name")
    if sched:
        try:
            valid_schedulers = list(flags.scheduler_list) if hasattr(flags, 'scheduler_list') else [
                "normal", "karras", "exponential", "sgm_uniform",
                "simple", "ddim_uniform", "lcm",
            ]
            if sched not in valid_schedulers:
                return None, _mcp_error(
                    "INVALID_SCHEDULER",
                    f"Scheduler '{sched}' is not available. Use get_config_info to list valid schedulers.",
                    parameter="scheduler_name",
                    received_value=sched,
                    valid_values_sample=valid_schedulers,
                )
        except Exception:
            pass  # Can't load scheduler list — skip validation

    # --- Style validation (lazy load) ---
    style_raw = args_dict.get("style_selections")
    if style_raw and str(style_raw).strip():
        styles = [s.strip() for s in str(style_raw).split(",")]
        try:
            import modules.sdxl_styles as _sxls
            valid_styles = list(_sxls.legal_style_names) if hasattr(_sxls, 'legal_style_names') else None
            if valid_styles:
                invalid_styles = [s for s in styles if s and s not in valid_styles]
                if invalid_styles:
                    return None, _mcp_error(
                        "INVALID_STYLE",
                        f"Style(s) '{', '.join(invalid_styles)}' not found. Use get_config_info.available_styles to list valid styles.",
                        parameter="style_selections",
                        received_value=style_raw,
                        valid_values_sample=valid_styles,
                    )
        except Exception:
            pass  # Can't load style list — skip validation

    # --- Inpaint mask required check ---
    inpaint_img = args_dict.get("inpaint_input_image")
    inpaint_mask = args_dict.get("inpaint_mask_image")
    if inpaint_img and not inpaint_mask:
        return None, _mcp_error(
            "MISSING_INPAINT_MASK",
            "inpaint_mask_image is required when inpaint_input_image is provided. Without a mask, the call degrades to normal text-to-image.",
            parameter="inpaint_mask_image",
            received_value="(not provided)",
        )

    # --- disable_preview warning (block, don't error) ---
    if args_dict.get("disable_preview"):
        sys.stderr.write("[MCP] WARN: disable_preview=true causes ~14x time increase. Consider omitting.\n")
        sys.stderr.flush()

    # --- AI-01: Resolve i2i_input_image (base64 → temp file, or path check) ---
    i2i_raw = args_dict.get("i2i_input_image")
    if i2i_raw:
        resolved, err = _resolve_image_input(i2i_raw, "i2i_input_image")
        if err:
            return None, err
        args_dict["i2i_input_image"] = resolved

    # --- AI-01: Resolve inpaint images ---
    if inpaint_img:
        resolved, err = _resolve_image_input(inpaint_img, "inpaint_input_image")
        if err:
            return None, err
        args_dict["inpaint_input_image"] = resolved
    if inpaint_mask:
        resolved, err = _resolve_image_input(inpaint_mask, "inpaint_mask_image")
        if err:
            return None, err
        args_dict["inpaint_mask_image"] = resolved

    # --- AI-01: Resolve image_prompts (ControlNet) base64 images ---
    img_prompts = args_dict.get("image_prompts", [])
    if img_prompts and isinstance(img_prompts, list):
        for i, ip in enumerate(img_prompts):
            if isinstance(ip, dict) and "image" in ip:
                resolved, err = _resolve_image_input(ip["image"], f"image_prompts[{i}].image")
                if err:
                    return None, err
                img_prompts[i]["image"] = resolved

    return args_dict, None


async def generate_image(args_dict):
    """Generate image via Fooocus worker (runs in thread executor)."""
    try:
        with open(str(FOOOCUS_ROOT / "gen_crash.log"), "a") as _fc:
            _fc.write(f"{time.time()}: handler_enter\n"); _fc.flush()
    except Exception:
        pass
    sys.stderr.write(f"[MCP] generate_image called, args keys: {list(args_dict.keys()) if isinstance(args_dict, dict) else 'NOT_DICT'}\n")
    sys.stderr.flush()

    try:
        prompt = args_dict.get("prompt", "")
        if not prompt or not prompt.strip():
            return json.dumps({"status": "error", "message": "Prompt is required."}, indent=2, ensure_ascii=False)

        # AI-02: Validate arguments before passing to Fooocus core
        validated_args, validation_err = _validate_generate_args(args_dict)
        if validation_err:
            return validation_err

        sys.stderr.write(f"[MCP] Building task args for prompt: {prompt[:80]}...\n")
        sys.stderr.flush()

        style_raw = args_dict.get("style_selections")
        style_list = [s.strip() for s in style_raw.split(",")] if style_raw else []

        loras_raw = args_dict.get("loras", [])
        if isinstance(loras_raw, str):
            try:
                import json as _json
                loras_raw = _json.loads(loras_raw)
            except Exception:
                loras_raw = []

        i2i_input_image = args_dict.get("i2i_input_image")
        inpaint_input_image = args_dict.get("inpaint_input_image")
        inpaint_mask_image = args_dict.get("inpaint_mask_image")
        if not inpaint_input_image and not inpaint_mask_image:
            inpaint_additional_prompt = ""
        else:
            inpaint_additional_prompt = args_dict.get("inpaint_additional_prompt", "")

        sys.stderr.write(f"[MCP] Calling _build_task_args...\n")
        sys.stderr.flush()

        task_args = _build_task_args(
            prompt=prompt,
            negative_prompt=args_dict.get("negative_prompt", ""),
            style_selections=style_list,
            performance_selection=args_dict.get("performance_selection", "Quality"),
            aspect_ratios_selection=args_dict.get("aspect_ratios_selection", "1024 to 1024"),
            image_number=int(args_dict.get("image_number", 1)),
            output_format=args_dict.get("output_format", "png"),
            image_seed=int(args_dict.get("seed", 0)),
            seed_random=bool(args_dict.get("seed_random", True)),
            sharpness=float(args_dict.get("sharpness", 2.0)),
            guidance_scale=float(args_dict.get("guidance_scale", 7.0)),

            # Model params
            base_model=args_dict.get("base_model"),
            refiner_model=args_dict.get("refiner_model"),
            refiner_switch=float(args_dict.get("refiner_switch", 0.8)),

            # LoRA
            loras=[{"name": l["name"], "weight": float(l["weight"])} for l in (loras_raw or [])],

            # Sampler & Scheduler
            sampler_name=args_dict.get("sampler_name"),
            scheduler_name=args_dict.get("scheduler_name"),

            # Clip Skip / Adaptive CFG
            clip_skip=int(args_dict.get("clip_skip", 1)),
            adaptive_cfg=float(args_dict.get("adaptive_cfg", 4.5)),

            # FreeU
            freeu_enabled=bool(args_dict.get("freeu_enabled", False)),
            freeu_b1=float(args_dict.get("freeu_b1", 1.01)),
            freeu_b2=float(args_dict.get("freeu_b2", 1.02)),
            freeu_s1=float(args_dict.get("freeu_s1", 0.99)),
            freeu_s2=float(args_dict.get("freeu_s2", 0.95)),

            # Image-to-Image / UOV
            i2i_input_image=i2i_input_image,
            i2i_method=args_dict.get("i2i_method", "Disabled"),

            # Inpaint / Outpaint
            inpaint_input_image=inpaint_input_image,
            inpaint_mask_image=inpaint_mask_image,
            inpaint_additional_prompt=inpaint_additional_prompt,
            outpaint_selections=args_dict.get("outpaint_selections", []),

            # ControlNet Image Prompt
            image_prompts=[{
                "image": ip.get("image"),
                "weight": float(ip.get("weight", 0.6)),
                "strength": float(ip.get("strength", 1.0)),
                "type": ip.get("type", "ImagePrompt"),
            } for ip in (args_dict.get("image_prompts") or [])],

            # Advanced flags
            disable_preview=bool(args_dict.get("disable_preview", False)),
            disable_intermediate_results=bool(args_dict.get("disable_intermediate_results", False)),
            black_out_nsfw=bool(args_dict.get("black_out_nsfw", False)),
            controlnet_softness=float(args_dict.get("controlnet_softness", 0.25)),
            canny_low_threshold=int(args_dict.get("canny_low_threshold", 64)),
            canny_high_threshold=int(args_dict.get("canny_high_threshold", 128)),
        )

        # Run blocking generation in a background thread + future to avoid asyncio deadlock with daemon worker
        try:
            _crash_path = str(FOOOCUS_ROOT / "gen_crash.log")
            with open(_crash_path, "a") as _fc:
                _fc.write(f"{time.time()}: before_executor len={len(task_args)}\n"); _fc.flush()
        except Exception:
            pass
        sys.stderr.write(f"[MCP] Task args built ({len(task_args)} items), starting generation...\n")
        sys.stderr.flush()

        # Use loop.run_in_executor for explicit thread pool scheduling
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, _run_generation_sync, task_args)
        # Bridge mode: compact JSON to avoid newlines breaking SSE data frames
        if os.environ.get('MCP_MODE') == 'bridge':
            res_str = json.dumps(result, separators=(',',':'), ensure_ascii=False)
        else:
            res_str = json.dumps(result, indent=2, ensure_ascii=False)
        sys.stderr.write(f"[MCP] Generation done: status={result.get('status')}, elapsed={result.get('elapsed_seconds', '?')}s\n")
        sys.stderr.flush()

        return res_str

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        sys.stderr.write(f"[MCP] generate_image EXCEPTION: {e}\n{tb[:500]}\n")
        sys.stderr.flush()
        return json.dumps({"status": "error", "message": str(e), "traceback": tb[:500]}, indent=2)


async def stop_generation(args_dict):
    """Stop the current generation task."""
    try:
        import ldm_patched.modules.model_management as model_management
        with model_management.interrupt_processing_mutex:
            model_management.interrupt_processing = True

        return json.dumps({"status": "stopped", "message": "Generation has been stopped."}, indent=2)

    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)}, indent=2)


async def get_config_info(args_dict):
    """Return available configuration options."""
    try:
        info = {
            "aspect_ratios": [
                "1024 to 1024", "1024 to 576", "1024 to 832", "1152 to 896",
                "1280 to 720", "1344 to 768", "1536 to 640", "1536 to 672",
                "1792 to 512", "1792 to 576", "1920 to 1080", "2048 to 2048",
            ],
            # AI-06: Performance modes with descriptions, estimated times, and default flag
            "performance_modes": [
                {
                    "name": "Quality",
                    "description": "Best quality output. Default mode for most use cases.",
                    "estimated_time_seconds": 30,
                    "default": True,
                },
                {
                    "name": "Speed",
                    "description": "Faster generation with slightly lower quality. Good balance for iterative workflows.",
                    "estimated_time_seconds": 16,
                    "default": False,
                },
                {
                    "name": "Extreme Speed",
                    "description": "WARNING: Despite the name, this mode is SLOWER than Speed on most GPUs (~23s vs ~10s). Core implementation issue. Prefer Speed for fast iteration.",
                    "estimated_time_seconds": 23,
                    "default": False,
                },
                {
                    "name": "Lightning",
                    "description": "Ultra-fast generation with reduced detail. Use only when speed is critical.",
                    "estimated_time_seconds": 8,
                    "default": False,
                },
                {
                    "name": "Hyper-SD",
                    "description": "Fastest mode using Hyper-SD model. Lowest quality but fastest generation.",
                    "estimated_time_seconds": 5,
                    "default": False,
                },
            ],
            "samplers": list(flags.sampler_list) if hasattr(flags, 'sampler_list') else [
                "euler", "euler_ancestral", "heun", "dpm_2", "dpm_2_ancestral",
                "lms", "dpm_fast", "dpm_adaptive", "dpmpp_2s_ancestral",
                "dpmpp_sde", "dpmpp_sde_gpu", "dpmpp_2m", "dpmpp_2m_sde",
                "dpmpp_2m_sde_gpu", "dpmpp_3m_sde", "dpmpp_3m_sde_gpu",
                "ddim", "uni_pc", "lcm", "tcd",
            ],
            "schedulers": list(flags.scheduler_list) if hasattr(flags, 'scheduler_list') else [
                "normal", "karras", "exponential", "sgm_uniform",
                "simple", "ddim_uniform", "lcm",
            ],
            "output_formats": ["png", "jpeg", "webp"],
            "default_model": config.default_base_model_name,
            "model_path": config.paths_checkpoints[0] if config.paths_checkpoints else "",
        }

        # List available checkpoint files
        model_dir = Path(config.paths_checkpoints[0]) if config.paths_checkpoints else None
        if model_dir and model_dir.exists():
            try:
                checkpoints = [f.name for f in model_dir.glob("*.safetensors")]
                info["available_checkpoints"] = checkpoints
            except Exception:
                pass

        # List available LoRA files (NEW)
        lora_dirs = config.paths_loras if hasattr(config, 'paths_loras') else []
        all_loras = []
        for ld in lora_dirs:
            lp = Path(ld)
            if lp.exists():
                try:
                    all_loras.extend([f.name for f in lp.glob("*.safetensors")])
                except Exception:
                    pass
        info["available_loras"] = all_loras

        # List available styles (NEW)
        try:
            import modules.sdxl_styles as sdxl_styles
            info["available_styles"] = list(sdxl_styles.legal_style_names) if hasattr(sdxl_styles, 'legal_style_names') else []
        except Exception:
            pass

        # I2I / UOV methods (NEW)
        info["i2i_methods"] = list(flags.uov_list) if hasattr(flags, 'uov_list') else [
            "Disabled", "Vary (Subtle)", "Vary (Strong)", "Upscale (1.5x)", "Upscale (2x)", "Upscale (Fast 2x)"
        ]

        # ControlNet Image Prompt types (NEW)
        info["image_prompt_types"] = list(flags.ip_list) if hasattr(flags, 'ip_list') else [
            "ImagePrompt", "CPDS", "PyraCanny", "FaceSwap"
        ]

        # AI-07: Parameter defaults and valid ranges for generate_image
        info["parameter_defaults"] = {
            "sharpness": {"default": 2.0, "min": 0.0, "max": 30.0, "description": "Creativity vs fidelity. Lower=more faithful to prompt, Higher=more creative."},
            "guidance_scale": {"default": 7.0, "min": 1.0, "max": 30.0, "description": "CFG scale. How closely the output follows the text prompt."},
            "clip_skip": {"default": 1, "min": 1, "max": 12, "description": "CLIP layers to skip. Higher=more abstract/creative interpretation."},
            "adaptive_cfg": {"default": 4.5, "min": 1.0, "max": 30.0, "description": "Dynamic CFG strength applied during early denoising steps."},
            "image_number": {"default": 1, "min": 1, "max": 8, "description": "Number of images to generate in one call."},
            "seed": {"default": 0, "min": 0, "max": 2**63 - 1, "description": "Fixed seed for reproducibility. Use 0 for random."},
            "seed_random": {"default": True, "type": "boolean", "description": "Whether to use a random seed each generation."},
            "refiner_switch": {"default": 0.8, "min": 0.0, "max": 1.0, "description": "Fraction of steps at which refiner model takes over (if refiner_model set)."},
            "controlnet_softness": {"default": 0.25, "min": 0.0, "max": 1.0, "description": "Softness parameter for ControlNet influence."},
            "canny_low_threshold": {"default": 64, "min": 0, "max": 255, "description": "Low threshold for Canny edge detection in PyraCanny mode."},
            "canny_high_threshold": {"default": 128, "min": 0, "max": 255, "description": "High threshold for Canny edge detection in PyraCanny mode."},
            "freeu_b1": {"default": 1.01, "description": "FreeU B1 parameter (enabled when freeu_enabled=true)."},
            "freeu_b2": {"default": 1.02, "description": "FreeU B2 parameter (enabled when freeu_enabled=true)."},
            "freeu_s1": {"default": 0.99, "description": "FreeU S1 parameter (enabled when freeu_enabled=true)."},
            "freeu_s2": {"default": 0.95, "description": "FreeU S2 parameter (enabled when freeu_enabled=true)."},
        }

        return json.dumps(info, indent=2, ensure_ascii=False)

    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)}, indent=2)


async def check_connection(args_dict):
    """Check if Fooocus worker is available."""
    try:
        import torch
        device_info = f"cuda:{torch.cuda.current_device()} - {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU"

        info = {
            "status": "connected",
            "gpu": device_info,
            "default_model": config.default_base_model_name,
            "model_path": config.paths_checkpoints[0] if config.paths_checkpoints else "",
        }

        # Add VRAM info if CUDA available
        if torch.cuda.is_available():
            try:
                total = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
                reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
                allocated = torch.cuda.memory_allocated(0) / (1024 ** 3)
                info["vram_total_gb"] = round(total, 1)
                info["vram_reserved_gb"] = round(reserved, 1)
                info["vram_allocated_gb"] = round(allocated, 1)
                info["vram_free_gb"] = round(total - reserved, 1)
            except Exception:
                pass

        return json.dumps(info, indent=2)
    except Exception as e:
        return json.dumps({"status": "error", "message": str(e)}, indent=2)


# towtowtow Tool Definitions towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow

TOOLS = [
    Tool(
        name="generate_image",
        description=(
            "Generate images from text prompt using Fooocus SDXL. BLOCKING call.\n\n"
            "KNOWN LIMITATIONS (Fooocus core, not MCP):\n"
            "- disable_preview=true causes ~14x time increase (core bug). DO NOT set to true; always use false or omit.\n"
            "- Extreme Speed mode is SLOWER than Speed (~23s vs ~10s) due to core implementation. Prefer Lightning for speed, Quality for quality.\n"
            "- Invalid style/sampler names are silently ignored by core. Use get_config_info first to validate values.\n"
            "- i2i_input_image: accepts base64 data (data:image/png;base64,...) or file path accessible by server process.\n"
            "- inpaint_mask_image is REQUIRED when inpaint_input_image is provided; omitting mask degrades to normal text-to-image."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                # towtow Core towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow
                "prompt": {"type": "string", "description": "Positive prompt describing the image. REQUIRED."},
                "negative_prompt": {"type": "string", "description": "Things to exclude. Default: ''"},
                "style_selections": {
                    "type": "string",
                    "description": (
                        "Comma-separated style names from get_config_info.available_styles. "
                        "Empty for defaults. Invalid names return error (validated by MCP layer)."
                    ),
                },
                "performance_selection": {
                    "type": "string",
                    "enum": ["Quality", "Speed", "Extreme Speed", "Lightning", "Hyper-SD"],
                    "description": (
                        "Performance mode. Default: Quality.\n"
                        "BENCHMARKED TIMES (RTX 5060 Ti, 1024x576): Lightning=4s, Speed=10s, Extreme Speed=23s, Quality=28s, Hyper-SD=39s.\n"
                        "WARNING: Extreme Speed is SLOWER than Speed (core limitation). Use Lightning for fastest results."
                    ),
                },
                "aspect_ratios_selection": {
                    "type": "string",
                    "description": (
                        'Dimensions like "1024 to 1024" or "512x512". Default: "1024 to 1024". '
                        "See get_config_info.aspect_ratios for valid values."
                    ),
                },
                "image_number": {"type": "integer", "minimum": 1, "maximum": 8, "description": "Number of images. Default: 1. Batch (4) is ~5% faster per image than single."},
                "output_format": {"type": "string", "enum": ["png", "jpeg", "webp"], "description": "Format. Default: png. JPEG=16% of PNG size. WebP=2% of PNG size."},
                "seed": {"type": "integer", "minimum": 0, "description": "Fixed seed for reproducibility. Use 0 with seed_random=True."},
                "seed_random": {"type": "boolean", "description": "Random seed each time. Default: true."},
                "sharpness": {"type": "number", "minimum": 0, "maximum": 30, "description": "Creativity vs fidelity. Default: 2.0. Range 0-30; higher = more creative but less faithful to prompt."},
                "guidance_scale": {"type": "number", "minimum": 1, "maximum": 30, "description": "Prompt adherence (CFG). Default: 7.0. Range 1-30; higher = stricter prompt following."},

                # towtow Model towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow
                "base_model": {"type": "string", "description": "Checkpoint filename (.safetensors) for base model. Default: config default (juggernautXL_v8Rundiffusion)."},
                "refiner_model": {"type": "string", "description": "Checkpoint filename for refiner model (applied at refiner_switch). Default: None."},
                "refiner_switch": {"type": "number", "minimum": 0, "maximum": 1, "description": "Fraction of steps to switch to refiner. Default: 0.8."},

                # towtow LoRA (5 slots) towtowtowtowtowtowtowtowtowtow
                "loras": {
                    "type": "array",
                    "items": {"type": "object", "properties": {"name": {"type": "string"}, "weight": {"type": "number"}}},
                    "description": (
                        'Array of LoRA objects [{"name": "xxx.safetensors", "weight": 0.8}]. Max 5 slots. '
                        "Weight range: -1 to 1. See get_config_info.available_loras for valid names."
                    ),
                },

                # towtow Sampler & Scheduler towtowtowtowtow
                "sampler_name": {
                    "type": "string",
                    "description": (
                        "Noise removal algorithm. Default: dpmpp_2m. Invalid names return error (validated by MCP layer). "
                        "See get_config_info.samplers for list. AVOID heunpp2 (2x slower than others)."
                    ),
                },
                "scheduler_name": {
                    "type": "string",
                    "description": (
                        "Noise schedule. Default: karras. Invalid names return error (validated by MCP layer). "
                        "See get_config_info.schedulers for list."
                    ),
                },

                # towtow Clip Skip / Adaptive CFG tow
                "clip_skip": {"type": "integer", "minimum": 1, "maximum": 12, "description": "CLIP layers to skip. Higher = more abstract. Default: 1. Range 1-12."},
                "adaptive_cfg": {"type": "number", "minimum": 1, "maximum": 30, "description": "Dynamic CFG strength. Default: 4.5. Range 1-30."},

                # towtow FreeU towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow
                "freeu_enabled": {"type": "boolean", "description": "Enable FreeU upscaled enhancement. Default: false."},
                "freeu_b1": {"type": "number", "description": "FreeU B1 param. Default: 1.01."},
                "freeu_b2": {"type": "number", "description": "FreeU B2 param. Default: 1.02."},
                "freeu_s1": {"type": "number", "description": "FreeU S1 param. Default: 0.99."},
                "freeu_s2": {"type": "number", "description": "FreeU S2 param. Default: 0.95."},

                # towtow Image-to-Image / UOV towtowtowtow
                "i2i_input_image": {
                    "type": "string",
                    "description": (
                        "Input image for I2I/UOV. Accepts: (1) base64 data URI 'data:image/png;base64,...', "
                        "(2) file path accessible by server process. File must exist; error returned if not found."
                    ),
                },
                "i2i_method": {
                    "type": "string",
                    "enum": ["Disabled", "Vary (Subtle)", "Vary (Strong)", "Upscale (1.5x)", "Upscale (2x)", "Upscale (Fast 2x)"],
                    "description": "I2I/UOV method. Default: Disabled. Requires i2i_input_image to be set.",
                },

                # towtow Inpaint / Outpaint towtowtowtowtowtow
                "inpaint_input_image": {
                    "type": "string",
                    "description": (
                        "Base64 or file path of image to inpaint. "
                        "WARNING: inpaint_mask_image is REQUIRED when this parameter is provided; omitting mask degrades to normal text-to-image."
                    ),
                },
                "inpaint_mask_image": {
                    "type": "string",
                    "description": (
                        "Base64 or file path of mask image (white=edit area, black=keep). "
                        "REQUIRED when inpaint_input_image is provided; error returned if missing."
                    ),
                },
                "inpaint_additional_prompt": {"type": "string", "description": "Additional prompt for inpainting region. Default: ''"},
                "outpaint_selections": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": 'Directions to expand: ["left", "right", "top", "bottom"]. Requires input image.',
                },

                # towtow ControlNet Image Prompt towtow
                "image_prompts": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "image": {"type": "string", "description": "Base64 data URI or server-accessible file path"},
                            "weight": {"type": "number", "description": "ControlNet weight. Default: 0.6"},
                            "strength": {"type": "number", "description": "Application strength (0-1). Default: 1.0"},
                            "type": {"type": "string", "enum": ["ImagePrompt", "CPDS", "PyraCanny", "FaceSwap"]},
                        },
                    },
                    "description": 'ControlNet image prompts [{"image": "...", "weight": 0.6, "strength": 1.0, "type": "ImagePrompt"}]. Max 4 slots.',
                },

                # towtow Advanced Flags towtowtowtowtowtowtowtowtowtow
                "disable_preview": {
                    "type": "boolean",
                    "description": (
                        "Disable generation previews. Default: false. "
                        "WARNING: Setting true causes ~14x time increase due to Fooocus core bug. DO NOT use unless required."
                    ),
                },
                "disable_intermediate_results": {"type": "boolean", "description": "Hide intermediate results. Default: false."},
                "black_out_nsfw": {"type": "boolean", "description": "Black out NSFW images. Default: false."},
                "controlnet_softness": {"type": "number", "minimum": 0, "maximum": 1, "description": "ControlNet softness. Default: 0.25. Range 0-1."},
                "canny_low_threshold": {"type": "integer", "description": "Canny edge low threshold. Default: 64."},
                "canny_high_threshold": {"type": "integer", "description": "Canny edge high threshold. Default: 128."},
            },
            "required": ["prompt"],
        },
    ),
    Tool(
        name="stop_generation",
        description=(
            "Stop the currently running image generation task. Uses signal file mechanism (~6s interrupt vs full ~43s).\n\n"
            "LIMITATION: Requires a second concurrent call (e.g., from another session or script). "
            "When using llama.cpp WebUI, generate_image is blocking—stop_generation cannot be called mid-generation from the same session. "
            "For testing: launch generation in one terminal, then call stop_generation from another."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="get_config_info",
        description=(
            "Get available models, samplers, aspect ratios, styles, LoRAs, and other configuration options.\n\n"
            "Returns: aspect_ratios, performance_modes (with estimated times), samplers, schedulers, output_formats, "
            "available_checkpoints, available_loras, available_styles, i2i_methods, image_prompt_types, parameter_defaults.\n\n"
            "TIP: Call once at session start and cache results. Use returned valid_values to avoid invalid parameter errors."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="check_connection",
        description=(
            "Check if Fooocus worker is available and return GPU info.\n\n"
            "Returns: status, gpu (device + model), default_model, model_path, free_vram_mb."
        ),
        inputSchema={"type": "object", "properties": {}},
    ),
]

# Map tool names to handlers
TOOL_HANDLERS = {
    "generate_image": generate_image,
    "stop_generation": stop_generation,
    "get_config_info": get_config_info,
    "check_connection": check_connection,
}


@server.list_tools()
async def list_tools():
    return TOOLS


@server.call_tool()
async def call_tool(name: str, arguments: dict):
    sys.stderr.write(f"[MCP] call_tool: {name}\n")
    sys.stderr.write(f"[MCP] args type={type(arguments).__name__}, keys={list(arguments.keys()) if isinstance(arguments, dict) else 'NOT_DICT'}\n")
    sys.stderr.flush()

    handler = TOOL_HANDLERS.get(name)
    if not handler:
        raise ValueError(f"Unknown tool: {name}")

    # Normalize: some MCP clients pass arguments as None or stringified JSON
    if arguments is None:
        arguments = {}
    elif isinstance(arguments, str):
        try:
            import json as _j
            arguments = _j.loads(arguments)
        except Exception:
            sys.stderr.write(f"[MCP] WARN: args is string but not valid JSON, using empty dict\n")
            sys.stderr.flush()
            arguments = {}

    result_text = await handler(arguments or {})
    sys.stderr.write(f"[MCP] call_tool done, result len={len(result_text)}\n")
    sys.stderr.flush()

    # For generate_image, also return ImageContent with base64 data
    if name == "generate_image":
        try:
            import json as _json
            data = _json.loads(result_text)
            contents = [TextContent(type="text", text=result_text)]
            for img in data.get("images", []):
                mime = img.get("mime", "image/png")
                has_b64 = img.get("has_base64", False)
                if has_b64:
                    # Re-read full base64 from file for ImageContent
                    img_path = img.get("path", "")
                    try:
                        with open(img_path, "rb") as f:
                            raw = f.read()
                            full_b64 = base64.b64encode(raw).decode("ascii")
                            contents.append(ImageContent(type="image", data=full_b64, mimeType=mime))
                    except Exception as e:
                        sys.stderr.write(f"[MCP] ImageContent read failed: {e}\n")
            return contents
        except Exception as e:
            sys.stderr.write(f"[MCP] ImageContent build failed: {e}\n")

    return [TextContent(type="text", text=result_text)]


# towtowtow Main Entry Point towtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtowtow

_worker_thread_started = False


def _init_fooocus(redirect_stdout=True):
    """Start Fooocus worker thread.

    Args:
        redirect_stdout: If True, redirect ALL native output to stderr/null
                         so only MCP JSON-RPC goes on the saved stdout pipe.
                         If False, leave stdout alone (bridge/SSE mode).
    """
    global _worker_thread_started
    if _worker_thread_started:
        return

    import threading as _threading

    if redirect_stdout:
        # Stdio mode: aggressive output isolation for opencode agent path.
        # Save the original stdout pipe (fd 1) that connects to MCP client.
        _saved_stdout_fd = os.dup(1)       # Original stdout → pipe to client

        # Redirect fd 1 to /dev/null so Fooocus print() cannot corrupt JSON-RPC
        try:
            import msvcrt as _msvcrt
            _null_fd = _msvcrt.open_osfhandle(os.open("NUL", os.O_WRONLY), os.O_WRONLY)
            os.dup2(_null_fd, 1)           # fd 1 → NUL for Fooocus native prints
        except Exception:
            _stderr_fd = os.dup(2)         # Fallback: redirect to stderr instead
            os.dup2(_stderr_fd, 1)

        sys.stdout = None                  # Disable Python-level print() entirely

        _wt = _threading.Thread(target=worker.worker, daemon=True)
        _wt.start()
        _worker_thread_started = True
        sys.stderr.write(f"[MCP] Worker thread started (PID={_wt.ident})\n")
        sys.stderr.flush()

        globals()["_mcp_stdout_fd"] = _saved_stdout_fd  # MCP writes use saved fd
    else:
        # Bridge mode: no fd redirect. async_worker.py already starts a daemon thread on import (line 1485).
        _worker_thread_started = True
        sys.stderr.write(f"[MCP] Worker thread skipped in bridge mode (async_worker auto-started)\n")
        sys.stderr.flush()

        globals()["_mcp_stdout_fd"] = 1  # MCP writes go to stdout (fd1) > bridge reads it


async def run_bridge_manual():
    """Bridge mode: bypass mcp SDK server.run(), manual JSON-RPC dispatch.

    This avoids the anyio TaskGroup + server.run() crash on HTTP disconnect.
    Worker reads stdin > routes method > calls handler > writes stdout.
    EOF on stdin is handled gracefully (sleep, no exit).
    """
    # Restore real sys.stdout >>> module-level redirector sends to stderr!
    import io as _io
    _real_stdout_fd = os.dup(1)
    sys.stdout = os.fdopen(_real_stdout_fd, "w", encoding="utf-8")

    _init_fooocus(redirect_stdout=False)

    # Exception hooks for thread safety
    def _excepthook(exc_type, exc_value, exc_tb):
        import traceback as tb
        trace = "".join(tb.format_exception(exc_type, exc_value, exc_tb))[:1000]
        sys.stderr.write(f"[MCP-BRIDGE] Thread error: {trace}\n")
        sys.stderr.flush()
    _old_hook = sys.excepthook
    sys.excepthook = _excepthook

    import threading as _th
    def _thread_excepthook(args):
        _excepthook(args.exc_type, args.exc_value, args.exc_traceback)
    _th.excepthook = _thread_excepthook

    initialized = False

    def _resp(data, resp_id=None):
        out = {"jsonrpc": "2.0"}
        if resp_id is not None:
            out["id"] = resp_id
        out.update(data)
        sys.stdout.write(json.dumps(out, separators=(',', ':'), ensure_ascii=False) + "\n")
        sys.stdout.flush()

    def _err(code, msg, resp_id=None):
        out = {"jsonrpc": "2.0", "error": {"code": code, "message": msg}}
        if resp_id is not None:
            out["id"] = resp_id
        sys.stdout.write(json.dumps(out, separators=(',', ':'), ensure_ascii=False) + "\n")
        sys.stdout.flush()

    # Use raw os.read(0) instead of sys.stdin.readline >>> survives pipe EOF better
    _stdin_fd = sys.stdin.fileno() if hasattr(sys.stdin, 'fileno') else 0
    loop = asyncio.get_event_loop()

    _read_buf = b""
    _req_count = 0

    sys.stderr.write("[MCP-BRIDGE] Manual dispatch loop started (raw fd transport)\n")
    sys.stderr.flush()

    while True:
        try:
            # Read from raw stdin fd >>> returns empty bytes on EOF, not exception
            data = await loop.run_in_executor(None, os.read, _stdin_fd, 8192)
            if not data:
                continue  # EOF >>> keep alive

            _read_buf += data
            while b"\n" in _read_buf:
                line_bytes, _read_buf = _read_buf.split(b"\n", 1)
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue

                try:
                    req = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Non-JSON (Fooocus print spam), skip

                _req_count += 1
                method = req.get("method", "")
                rid = req.get("id")
                params = req.get("params", {}) or {}
                sys.stderr.write(f"[MCP-BRIDGE] Req #{_req_count}: {method} id={rid}\n")
                sys.stderr.flush()

                try:
                    if method == "initialize":
                        initialized = True
                        _resp({
                            "result": {
                                "protocolVersion": "2024-11-05",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "fooocus-mcp", "version": "0.8"}
                            }
                        }, resp_id=rid)

                    elif method == "notifications/initialized":
                        pass  # No response for notifications

                    elif method == "tools/list":
                        tool_dicts = [t.model_dump(by_alias=True, exclude_none=True) for t in TOOLS]
                        _resp({"result": {"tools": tool_dicts}}, resp_id=rid)

                    elif method == "tools/call":
                        tool_name = params.get("name", "")
                        arguments = params.get("arguments", {}) or {}
                        handler = TOOL_HANDLERS.get(tool_name)
                        if not handler:
                            _err(-32601, f"Unknown tool: {tool_name}", resp_id=rid)
                        else:
                            sys.stderr.write(f"[MCP-BRIDGE] Calling handler {tool_name}...\n")
                            sys.stderr.flush()

                            # stop_generation sets interrupt flag + returns immediately (fire-and-forget pattern)
                            if tool_name == "stop_generation":
                                import ldm_patched.modules.model_management as model_mgmt
                                with model_mgmt.interrupt_processing_mutex:
                                    model_mgmt.interrupt_processing = True
                                _resp({"result": {"content": [{"type": "text", "text": json.dumps({"status": "stopped"})}]}}, resp_id=rid)

                            elif tool_name == "generate_image":
                                t0 = time.time()
                                result_text = _generate_image_sync(arguments)
                                elapsed_gen = time.time() - t0 if 't0' in dir() else 0
                                sys.stderr.write(f"[MCP-BRIDGE] Gen done, len={len(result_text)}\n")
                                sys.stderr.flush()

                                try:
                                    data_gen = json.loads(result_text)
                                    contents = [{"type": "text", "text": result_text}]
                                    for img in data_gen.get("images", []):
                                        mime = img.get("mime", "image/png")
                                        if img.get("has_base64"):
                                            try:
                                                with open(img["path"], "rb") as f:
                                                    full_b64 = base64.b64encode(f.read()).decode("ascii")
                                                    contents.append({"type": "image", "data": full_b64, "mimeType": mime})
                                            except Exception:
                                                pass
                                    _resp({"result": {"content": contents}}, resp_id=rid)
                                except json.JSONDecodeError as e:
                                    sys.stderr.write(f"[MCP-BRIDGE] JSON parse failed: {e}\n")
                                    _err(-32603, "Failed to parse generation result", resp_id=rid)

                            else:
                                result_text = await handler(arguments)
                                _resp({"result": {"content": [{"type": "text", "text": result_text}]}}, resp_id=rid)

                    elif method.startswith("notifications/"):
                        pass  # No response for notifications

                    else:
                        _err(-32601, f"Method not found: {method}", resp_id=rid)

                except Exception as e:
                    sys.stderr.write(f"[MCP-BRIDGE] Handler error: {e}\n")
                    sys.stderr.flush()
                    import traceback
                    for l in traceback.format_exc().split('\n')[:10]:
                        sys.stderr.write(f"[MCP-BRIDGE]   {l}\n")
                    sys.stderr.flush()
                    _err(-32603, str(e), resp_id=rid)

        except OSError as e:
            # os.read can throw EBADF or EIO on broken pipe
            sys.stderr.write(f"[MCP-BRIDGE] os.read error (keeping alive): {e}\n")
            sys.stderr.flush()
            await asyncio.sleep(0.5)
        except Exception as e:
            sys.stderr.write(f"[MCP-BRIDGE] Loop error (keeping alive): {type(e).__name__}: {e}\n")
            sys.stderr.flush()
            await asyncio.sleep(0.1)


async def run_stdio():
    """Run as stdio MCP server. Uses manual dispatch (no server.run/anyio) so Fooocus
       print spam cannot corrupt JSON-RPC pipe."""

    _init_fooocus(redirect_stdout=True)

    # Exception hooks for thread safety
    def _excepthook(exc_type, exc_value, exc_tb):
        import traceback as tb
        trace = "".join(tb.format_exception(exc_type, exc_value, exc_tb))[:1000]
        sys.stderr.write(f"[MCP-STDIO] Thread error: {trace}\n")
        sys.stderr.flush()
    _old_hook = sys.excepthook
    sys.excepthook = _excepthook

    import threading as _th
    def _thread_excepthook(args):
        _excepthook(args.exc_type, args.exc_value, args.exc_traceback)
    _th.excepthook = _thread_excepthook

    initialized = False
    mcp_fd = globals().get("_mcp_stdout_fd", 1)

    def _write_resp(data, resp_id=None):
        out = {"jsonrpc": "2.0"}
        if resp_id is not None:
            out["id"] = resp_id
        out.update(data)
        payload = (json.dumps(out, separators=(',', ':'), ensure_ascii=False) + "\n").encode("utf-8")
        try:
            os.write(mcp_fd, payload)
        except Exception as e:
            sys.stderr.write(f"[MCP-STDIO] Write error: {e}\n")
            sys.stderr.flush()

    def _write_err(code, msg, resp_id=None):
        out = {"jsonrpc": "2.0", "error": {"code": code, "message": msg}}
        if resp_id is not None:
            out["id"] = resp_id
        payload = (json.dumps(out, separators=(',', ':'), ensure_ascii=False) + "\n").encode("utf-8")
        try:
            os.write(mcp_fd, payload)
        except Exception as e:
            sys.stderr.write(f"[MCP-STDIO] Write error: {e}\n")
            sys.stderr.flush()

    _stdin_fd = sys.stdin.fileno() if hasattr(sys.stdin, 'fileno') else 0
    loop = asyncio.get_event_loop()
    _read_buf = b""
    _req_count = 0

    sys.stderr.write("[MCP-STDIO] Manual dispatch loop started (raw fd transport)\n")
    sys.stderr.flush()

    while True:
        try:
            data = await loop.run_in_executor(None, os.read, _stdin_fd, 8192)
            if not data:
                continue  # EOF > keep alive

            _read_buf += data
            while b"\n" in _read_buf:
                line_bytes, _read_buf = _read_buf.split(b"\n", 1)
                line = line_bytes.decode("utf-8", errors="replace").strip()
                if not line:
                    continue

                try:
                    req = json.loads(line)
                except json.JSONDecodeError:
                    continue  # Non-JSON noise, skip

                _req_count += 1
                method = req.get("method", "")
                rid = req.get("id")
                params = req.get("params", {}) or {}
                sys.stderr.write(f"[MCP-STDIO] Req #{_req_count}: {method} id={rid}\n")
                sys.stderr.flush()

                try:
                    if method == "initialize":
                        initialized = True
                        _write_resp({
                            "result": {
                                "protocolVersion": "2024-11-05",
                                "capabilities": {"tools": {}},
                                "serverInfo": {"name": "fooocus-mcp", "version": "0.8"}
                            }
                        }, resp_id=rid)

                    elif method == "notifications/initialized":
                        pass  # No response for notifications

                    elif method == "tools/list":
                        tool_dicts = [t.model_dump(by_alias=True, exclude_none=True) for t in TOOLS]
                        _write_resp({"result": {"tools": tool_dicts}}, resp_id=rid)

                    elif method == "tools/call":
                        tool_name = params.get("name", "")
                        arguments = params.get("arguments", {}) or {}
                        handler = TOOL_HANDLERS.get(tool_name)
                        if not handler:
                            _write_err(-32601, f"Unknown tool: {tool_name}", resp_id=rid)
                        else:
                            sys.stderr.write(f"[MCP-STDIO] Calling handler {tool_name}...\n")
                            sys.stderr.flush()
                            t0 = time.time()

                            if tool_name == "generate_image":
                                result_text = _generate_image_sync(arguments)
                            else:
                                result_text = await handler(arguments)

                            elapsed = time.time() - t0
                            sys.stderr.write(f"[MCP-STDIO] Handler {tool_name} done in {elapsed:.1f}s\n")
                            sys.stderr.flush()

                            if tool_name == "generate_image":
                                try:
                                    data_gen = json.loads(result_text)
                                    contents = [{"type": "text", "text": result_text}]
                                    for img in data_gen.get("images", []):
                                        mime = img.get("mime", "image/png")
                                        if img.get("has_base64"):
                                            img_path = img.get("path", "")
                                            try:
                                                with open(img_path, "rb") as f:
                                                    full_b64 = base64.b64encode(f.read()).decode("ascii")
                                                    contents.append({"type": "image", "data": full_b64, "mimeType": mime})
                                            except Exception:
                                                pass
                                    _write_resp({"result": {"content": contents}}, resp_id=rid)
                                except json.JSONDecodeError as e:
                                    sys.stderr.write(f"[MCP-STDIO] JSON parse failed: {e}\n")
                                    _write_err(-32603, "Failed to parse generation result", resp_id=rid)
                            else:
                                _write_resp({"result": {"content": [{"type": "text", "text": result_text}]}}, resp_id=rid)

                    elif method.startswith("notifications/"):
                        pass  # No response for notifications

                    else:
                        _write_err(-32601, f"Method not found: {method}", resp_id=rid)

                except Exception as e:
                    sys.stderr.write(f"[MCP-STDIO] Req #{_req_count} error: {type(e).__name__}: {e}\n")
                    sys.stderr.flush()
                    _write_err(-32603, f"Internal error: {str(e)[:200]}", resp_id=rid)

        except Exception as e:
            sys.stderr.write(f"[MCP-STDIO] Loop error (keeping alive): {type(e).__name__}: {e}\n")
            sys.stderr.flush()
            await asyncio.sleep(0.1)


async def run_sse(port: int):
    """Run as SSE HTTP MCP server using Starlette (standard MCP pattern)."""
    from mcp.server.sse import SseServerTransport
    try:
        from starlette.applications import Starlette
        from starlette.routing import Route
    except ImportError:
        sys.stderr.write("[MCP] ERROR: starlette not installed\n")
        raise

    _init_fooocus(redirect_stdout=False)

    sse_transport = SseServerTransport("/messages/")

    async def mcp_asgi(scope, receive, send):
        """Minimal ASGI router -> no Starlette needed."""
        if scope["type"] != "http":
            return

        path = scope.get("path", "")
        method = scope.get("method", "")

        sys.stderr.write(f"[MCP] SSE {method} {path}\n")
        sys.stderr.flush()

        if path == "/mcp" and method == "GET":
            async with sse_transport.connect_sse(
                scope, receive, send
            ) as (read_stream, write_stream):
                init_opts = server.create_initialization_options()
                await server.run(read_stream, write_stream, init_opts)
        elif path.startswith("/messages/") and method == "POST":
            await sse_transport.handle_post_message(scope, receive, send)
        else:
            resp_body = b"Not Found"
            await send({
                "type": "http.response.start",
                "status": 404,
                "headers": [[b"content-length", str(len(resp_body)).encode()]],
            })
            await send({"type": "http.response.body", "body": resp_body})

    app = mcp_asgi

    sys.stderr.write(f"[MCP] SSE HTTP server starting on port {port}\n")
    sys.stderr.flush()

    # Restore real stdout toX Fooocus may have wrapped it, and uvicorn needs isatty()
    if hasattr(sys.stdout, "fileno"):
        _real_stdout_fd = os.dup(1)
        try:
            sys.stdout = open(_real_stdout_fd, "w", encoding="utf-8")
        except Exception:
            pass

    import uvicorn
    config = uvicorn.Config(app, host="0.0.0.0", port=port, log_config=None, access_log=False)
    srv = uvicorn.Server(config)
    await srv.serve()


if __name__ == "__main__":
    # Use env vars instead of CLI args, because Fooocus args_manager intercepts --* flags
    mcp_mode = os.environ.get("MCP_MODE", "stdio").lower()  # "stdio" / "bridge" / "sse"
    sse_port = int(os.environ.get("MCP_PORT", "31100"))

    mode_label = {"stdio": "stdio (opencode agent)", "bridge": "bridge (streamable HTTP via f_sse_bridge.py)", "sse": f"SSE HTTP (port={sse_port})"}.get(mcp_mode, mcp_mode)
    sys.stderr.write(f"[MCP] Fooocus MCP Server starting...\n")
    sys.stderr.write(f"[MCP] Fooocus root: {FOOOCUS_ROOT}\n")
    sys.stderr.write(f"[MCP] Mode: {mode_label}\n")
    sys.stderr.flush()

    if mcp_mode == "sse":
        asyncio.run(run_sse(sse_port))
    elif mcp_mode == "bridge":
        asyncio.run(run_bridge_manual())
    else:
        asyncio.run(run_stdio())

