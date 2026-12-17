# ComfyUI-ObsSplat

Native ComfyUI custom nodes for **[ObsSplat](https://github.com/latrixlabs/obs-splat)** — a lightweight 20.21M-parameter continuous space-time video super-resolution model supporting simultaneous `×2 / ×4 / ×6 / ×8` upscaling and `×1–×8` frame interpolation, scene-cut-aware streaming, VRAM-aware auto-tiling, ROI zoom, and zero-overhead LoRA adapters.

Works on **Linux and Windows** (including ComfyUI Portable), with **Triton 3.6 / 3.7 / 3.8**, `triton-windows`, or **zero Triton** via the built-in Pure PyTorch CUDA backend.

## Installation

### Option 1: ComfyUI Manager (Recommended)

- **Search:** Open **ComfyUI Manager → Custom Nodes Manager**, search for **`ObsSplat`**, and click **Install**.
- **Install via Git URL:** Open **ComfyUI Manager → Install via Git URL** and paste:
  ```text
  https://github.com/latrixlabs/ComfyUI-ObsSplat
  ```
- Restart ComfyUI. ComfyUI Manager automatically installs `obs-splat>=0.1.1` from `requirements.txt`.

### Option 2: Manual Install (Linux / Standard venv)

```bash
cd /path/to/ComfyUI/custom_nodes
git clone https://github.com/latrixlabs/ComfyUI-ObsSplat.git
pip install -r ComfyUI-ObsSplat/requirements.txt
```

### Option 3: Windows ComfyUI Portable (Embedded Python)

Run from your `ComfyUI_windows_portable` root folder:

```powershell
git clone https://github.com/latrixlabs/ComfyUI-ObsSplat.git ComfyUI\custom_nodes\ComfyUI-ObsSplat
.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-ObsSplat\requirements.txt
```

Restart ComfyUI. The nodes appear under **`video/ObsSplat`**.

> **Windows & Triton compatibility note:** You do **not** need to upgrade PyTorch or Triton. In `obs-splat>=0.1.1`, `backend = "auto"` automatically disables experimental Gluon/TMA kernels and CUDA graphs on Windows and Triton `< 3.8`, probes `triton-windows` with a 1 ms smoke check, and falls back seamlessly to the Pure PyTorch CUDA backend if Triton is missing or cannot compile. You can also select `backend = "pytorch"` directly on **ObsSplat Load Model (+ LoRA)** at any time.

## Ready-to-Use Workflows

ComfyUI automatically exposes the bundled workflows under **Workflow → Browse Templates → ComfyUI-ObsSplat**, or drag any JSON from [`example_workflows/`](example_workflows/) straight onto the canvas:

| Workflow | Nodes Required | Purpose |
|---|---|---|
| [`example_workflows/obssplat_video_upscale_core.json`](example_workflows/obssplat_video_upscale_core.json) | Built-in ComfyUI core video nodes only | Zero extra packs: `LoadVideo` → `ObsSplatUpscale` (`×4` space, `×2` time, Auto VRAM tiling) → `ObsSplatStabilize` → `SaveVideo` |
| [`example_workflows/obssplat_video_upscale_vhs.json`](example_workflows/obssplat_video_upscale_vhs.json) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Standard Wan / LTX video pipeline with post-upscale HR stabilization and audio passthrough |
| [`example_workflows/obssplat_roi_zoom_vhs.json`](example_workflows/obssplat_roi_zoom_vhs.json) | [ComfyUI-VideoHelperSuite](https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite) | Low-VRAM `×8` Region-of-Interest zoom upscale followed by HR stabilization |

## Included Nodes

| Node | Inputs | Outputs | Description |
|---|---|---|---|
| **ObsSplat Load Model (+ LoRA)** (`ObsSplatLoader`) | `weights_path`, `device`, optional `lora_path`, `lora_scale`, `backend` (`auto` / `triton` / `pytorch`), `auto_download`, `offload_to_cpu` | `OBSSPLAT_MODEL` | Resolves weights from `weights_path`, `ComfyUI/models/obssplat/`, `$OBSSPLAT_WEIGHTS`, or cache; auto-downloads SHA-256-verified `obssplat.safetensors` (77.2 MiB) when `auto_download=true`; merges LoRA in FP32 with zero inference overhead; offloads back to CPU between runs. |
| **ObsSplat Video Stabilize** (`ObsSplatStabilize`) | `images`, optional `enabled`, `smoothing_radius`, `strength`, `border_mode` (`auto_crop_zoom` / `reflect` / `replicate` / `black`), `max_zoom`, `stabilize_rotation`, `scene_cut`, `scene_cut_threshold` | `IMAGE`, `crop_zoom` | Scene-cut-aware optical-flow (forward-backward LK + RANSAC) camera stabilization. Designed to run **after** `ObsSplatUpscale` so ObsSplat extracts maximum sub-pixel detail from un-warped raw LR frames first; single-pass FP32 cubic warp with automatic minimal border-free zoom and `enabled` bypass toggle. |
| **ObsSplat Video Upscale** (`ObsSplatUpscale`) | `model`, `images`, `scale`, `time_scale`, optional `exposure`, `scene_cut`, `tile` (`0` = Auto VRAM), `overlap`, `halo` | `IMAGE`, `frame_count` | Constant-VRAM streaming upscale (`(T - 1) * time_scale + 1` output frames) with live ComfyUI progress bar, cancel/interrupt support, automatic `comfy.model_management` VRAM handoff, and auto-tiling. |
| **ObsSplat ROI Zoom Upscale** (`ObsSplatUpscaleROI`) | `model`, `images`, `scale`, `time_scale`, `y0`, `x0`, `y1`, `x1`, optional `halo`, `tile`, `overlap` | `IMAGE`, `frame_count` | High-scale zoom (e.g. `×8`) on a specific LR bounding box with spatial context halo. |

## VRAM & Video Length

Peak GPU memory stays **constant regardless of video length** (20-frame sliding window) and scales automatically with **`tile = 0` (`Auto VRAM`)**:

| Tile (`halo=16` patch) | GPU VRAM | Portable `triton` (alloc / res) | Pure `pytorch` CUDA (alloc / res) |
|---|---|---:|---:|
| `128` (`160×160`) | 6 GB+ | 1.13 / 2.08 GiB | 1.72 / 2.67 GiB |
| `192` (`224×224`) | 8 GB+ | 2.10 / 3.44 GiB | 3.09 / 4.91 GiB |
| `256` (`288×288`) | 12–16 GB+ | 3.41 / 5.43 GiB | 4.89 / 7.67 GiB |
| `320` (`352×352`) | 16–24 GB+ | 5.05 / 8.15 GiB | 7.16 / 11.62 GiB |
| `448` (`480×480`) | 24–32 GB+ | 9.30 / 15.66 GiB | 13.03 / 21.87 GiB |

- **Frame Rate:** ComfyUI `IMAGE` tensors carry no FPS metadata. In `CreateVideo` or `VHS_VideoCombine`, set output frame rate to `input_fps × time_scale`.
- **Long Videos / 4K–8K:** Inside ComfyUI, maximum clip length is bounded by **system RAM** (`float32` `IMAGE` batch: ~1.1 GB per 100 frames at 720p). For long or 4K/8K videos, use the streaming CLI (`obssplat upscale`), which writes straight to FFmpeg in constant RAM and VRAM.

## Links

- Core library & CLI: [latrixlabs/obs-splat](https://github.com/latrixlabs/obs-splat)
- Documentation: [docs.latrixlabs.com/obssplat](https://docs.latrixlabs.com/obssplat/features/web-studio-and-comfyui)
- Weights (Apache-2.0): [huggingface.co/latrixlabs/obs-splat](https://huggingface.co/latrixlabs/obs-splat)
- Interactive Demo: [huggingface.co/spaces/hamuz/obs-splat](https://huggingface.co/spaces/hamuz/obs-splat)

## License

Apache License 2.0 — see [LICENSE](LICENSE).
