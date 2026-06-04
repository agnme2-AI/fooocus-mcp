# fooocus-mcp — Dual-Transport MCP Server for Fooocus

[![MCP Protocol](https://img.shields.io/badge/MCP-2024--11--05-orange)](https://modelcontextprotocol.io)
[![Status](https://img.shields.io/badge/status-production--ready-green)](#)
[![License](https://img.shields.io/badge/license-MIT-blue)](#license)

Turn [Fooocus](https://github.com/lllyasviel/Fooocus) (SDXL image generator) into a standard **MCP Server** — AI agents can generate images via tool calls, no Gradio UI needed.

## Overview

This project wraps Fooocus as an MCP server with two transport modes:

| Mode | Transport | Use Case |
|------|-----------|----------|
| **Stdio** | stdin/stdout pipe | opencode agent (local subprocess) |
| **Bridge HTTP** | Streamable HTTP `POST /mcp` | llama.cpp WebUI, any HTTP MCP client |

### What You Get

- 4 tools: `generate_image`, `stop_generation`, `check_connection`, `get_config_info`
- Parameter validation layer — invalid params return instant structured errors (<1s)
- i2i base64 support — data URI → temp file pipeline
- Multi-gen stable — worker survives consecutive generations

### Architecture

```
Stdio Mode:     opencode agent ◄══ pipe ══► f_mcp_server.py run_stdio()
Bridge Mode:    llama.cpp WebUI ──POST /mcp──► f_sse_bridge.py ► f_mcp_server.py run_bridge_manual()
```

---

## Prerequisites

### 1. Install Fooocus

Download and install [Fooocus](https://github.com/lllyasviel/Fooocus) normally:

```bash
# Clone Fooocus (or download portable version)
git clone https://github.com/lllyasviel/Fooocus.git
cd Fooocus

# Run once to trigger model downloads (~10GB)
.\run.bat   # Windows
```

**After first run**, shut down Fooocus. You now have `python_embeded/` and downloaded models ready.

### 2. GPU Requirements

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| GPU VRAM | 8GB | 16GB+ |
| CUDA | Yes (NVIDIA) | — |
| Model storage | ~10GB | — |

Tested on RTX 5060 Ti (16GB VRAM).

---

## Installation

### Option A: Copy Files Directly

```bash
# Place these 3 files into your Fooocus root directory:
cp f_mcp_server.py    /path/to/Fooocus/
cp f_sse_bridge.py    /path/to/Fooocus/
cp f_safe_cleanup.py  /path/to/Fooocus/
```

After copying, your Fooocus directory should look like:

```
Fooocus/
├── python_embeded/           # Fooocus bundled Python (pre-existing)
├── modules/                  # Fooocus core (pre-existing)
├── f_mcp_server.py           # ← Added by this project
├── f_sse_bridge.py           # ← Added by this project
└── f_safe_cleanup.py         # ← Added by this project
```

### Option B: Git Clone into Fooocus

```bash
cd /path/to/Fooocus/
git clone https://github.com/YOUR_USERNAME/fooocus-mcp.git .tmp_mcp
mv .tmp_mcp/f_*.py ./
rm -rf .tmp_mcp
```

---

## Usage

### Mode 1: Stdio (opencode agent)

Add to your opencode MCP configuration (`opencode.json` or equivalent):

```jsonc
{
  "mcpServers": {
    "fooocus": {
      "command": "/path/to/Fooocus/python_embeded/python.exe",
      "args": ["f_mcp_server.py"],
      "cwd": "/path/to/Fooocus"
    }
  }
}
```

The agent will automatically launch and manage the subprocess. First call triggers model loading (~10-60s).

### Mode 2: Bridge HTTP (llama.cpp WebUI)

**Launch bridge server (PowerShell)**:

```powershell
Start-Process -FilePath "H:\...\Fooocus\python_embeded\python.exe" `
  -ArgumentList "-u f_sse_bridge.py" `
  -WorkingDirectory "H:\...\Fooocus" `
  -WindowStyle Hidden   # IMPORTANT: prevents handle pollution

# Wait for model load (~10-60s)
Start-Sleep -Seconds 20

# Verify health
curl http://127.0.0.1:31100/health
# Expected: {"status": "ok", "type": "sse-bridge"}
```

**llama.cpp WebUI MCP config**: Set streamable HTTP endpoint to `http://127.0.0.1:31100/mcp`.

### Shutdown

```powershell
# Safe cleanup — kills ONLY Fooocus python_embeded processes
& "H:\...\Fooocus\python_embeded\python.exe" f_safe_cleanup.py

# ⚠️ NEVER do this — it kills Docker Desktop and other Python services:
# taskkill /F /IM python.exe
```

---

## Available Tools

### `generate_image` — Generate images from text prompt (BLOCKING)

**Example**:
```json
{
  "method": "tools/call",
  "params": {
    "name": "generate_image",
    "arguments": {
      "prompt": "a red apple on a wooden table, photorealistic",
      "performance_selection": "Quality",
      "image_number": 1
    }
  }
}
```

**Key parameters**:

| Parameter | Type | Default | Range | Description |
|-----------|------|---------|-------|-------------|
| `prompt` | string | (required) | — | Text description for image generation |
| `negative_prompt` | string | "" | — | Things to exclude |
| `performance_selection` | enum | "Quality" | Quality/Speed/Extreme Speed/Lightning/Hyper-SD | Mode: speed vs quality |
| `image_number` | int | 1 | 1-8 | Images per call |
| `aspect_ratios_selection` | string | "1024 to 1024" | — | Output dimensions |
| `output_format` | enum | "png" | png/jpeg/webp | File format |
| `style_selections` | string | "" | — | Comma-separated style names (query via get_config_info) |
| `sharpness` | float | 2.0 | 0-30 | Creativity vs fidelity |
| `guidance_scale` | float | 7.0 | 1-30 | Prompt adherence (CFG scale) |
| `seed` | int | 0 (random) | 0-max | Fixed seed for reproducibility |

**i2i (image-to-image)**:
```json
{
  "arguments": {
    "prompt": "make it a watercolor painting",
    "i2i_method": "Vary (Subtle)",
    "i2i_input_image": "/path/to/image.png"
  }
}
```

Supports base64 data URI: `"data:image/png;base64,iVBOR..."`

**Inpaint**:
```json
{
  "arguments": {
    "prompt": "red rose",
    "inpaint_input_image": "/path/to/image.png",
    "inpaint_mask_image": "/path/to/mask.png"
  }
}
```

⚠️ `inpaint_input_image` requires `inpaint_mask_image`.

**Response**:
```json
{
  "status": "success",
  "images": [{"path": "/absolute/path/to/output.png"}],
  "elapsed_seconds": 28.4
}
```

### `get_config_info` — List all available options

Query before calling generate_image to get valid values:
- `performance_modes`: modes with descriptions, estimated times
- `available_styles`: ~279 style names
- `samplers`: 24 samplers (dpmpp_2m, euler, lcm...)
- `schedulers`: 11 schedulers (karras, normal...)
- `parameter_defaults`: 15 params with defaults/ranges

### `check_connection` — Check GPU and VRAM status

Returns: GPU name, CUDA device, VRAM total/reserved/allocated/free.

### `stop_generation` — Interrupt running generation

Uses signal file mechanism (~6s interrupt vs full ~43s).

⚠️ Requires a concurrent session (MCP protocol is synchronous/blocking).

---

## Warnings & Known Limitations

| Issue | Details | Workaround |
|-------|---------|------------|
| **Extreme Speed slower than Speed** | Core bug: ~23s vs ~16s on RTX 5060 Ti | Use `Speed` for fast iteration |
| **disable_preview=true → 14x time increase** | Preview and final gen run separately | Always use `false` or omit |
| **stop_generation needs concurrent session** | MCP protocol is blocking | Call from separate HTTP client (bridge mode) |

---

## Project Files

| File | Purpose | Size |
|------|---------|------|
| `f_mcp_server.py` | MCP Server core — dual-transport dispatch, validation layer, tool handlers, i2i pipeline | ~85KB |
| `f_sse_bridge.py` | Bridge HTTP proxy — aiohttp server, persistent worker management, auto-respawn | ~28KB |
| `f_safe_cleanup.py` | Process cleanup utility — psutil-based targeted kill (spares Docker Desktop) | ~2KB |

---

## Technical Notes

### Why `-WindowStyle Hidden` for Bridge Launch?

This is critical: `-NoNewWindow` still shares console handles with the parent shell, causing stdout/stderr conflicts. `-WindowStyle Hidden` forces Windows to create a separate invisible Console Host — zero handle leakage back to agent terminal.

### Why Manual Dispatch Instead of `server.run()`?

Fooocus core import generates massive print spam during model loading. The mcp SDK's `anyio TaskGroup` crashes on buffer overflow or pipe EOF. Manual dispatch with raw fd (`os.read(0)`) survives EOF gracefully.

### Validation Layer

Invalid parameters are caught at the MCP layer (<1s instant error) rather than silently failing in Fooocus core:
- Enum checks: performance mode, output format, sampler, scheduler, style
- Range checks: image_number (1-8)
- Required checks: inpaint mask when inpaint input provided

---

## Verification Checklist

After installation, verify everything works:

```powershell
cd /path/to/Fooocus/

# 1. Launch bridge server
Start-Process -FilePath ".\python_embeded\python.exe" `
  -ArgumentList "-u f_sse_bridge.py" `
  -WindowStyle Hidden

# 2. Wait for model load (~30s)
Start-Sleep -Seconds 30

# 3. Health check
curl http://127.0.0.1:31100/health
# Expected: {"status": "ok", "type": "sse-bridge"}

# 4. Check GPU connection (via MCP tool call)
# POST to /mcp with check_connection tool call

# 5. Generate a test image (Speed mode, ~16s)
# POST to /mcp with generate_image tool call

# 6. Clean shutdown when done
& .\python_embeded\python.exe f_safe_cleanup.py
```

---

## License

This MCP wrapper code is released under the MIT License. Fooocus itself is licensed separately — see [lllyasviel/Fooocus](https://github.com/lllyasviel/Fooocus).

### AI-Developed Project

This project was developed entirely by an AI agent (opencode CLI + qwen3.5-27b model) through iterative terminal interaction. The MCP layer code, bridge server, validation system, and documentation were all authored autonomously. Human involvement was limited to initial requirements definition and final review.
