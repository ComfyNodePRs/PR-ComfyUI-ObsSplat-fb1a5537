"""ComfyUI custom nodes wrapping ObsSplat constant-memory streaming inference and LoRA merge-on-load.

Integrates with ``comfy.model_management``, ``comfy.utils.ProgressBar``, and ``folder_paths``
when running inside ComfyUI while remaining directly callable in standalone Python/pytest.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import obssplat
import torch
from obssplat.api import configure_runtime
from obssplat.weights import DEFAULT_FILENAME, download_weights, resolve_weights

try:
    import comfy.model_management as _comfy_mm
except ImportError:
    _comfy_mm = None

try:
    import comfy.utils as _comfy_utils
except ImportError:
    _comfy_utils = None

try:
    import folder_paths as _folder_paths
except ImportError:
    _folder_paths = None

_MODEL_CACHE: dict[tuple, object] = {}


def _iter_uint8_frames(images: torch.Tensor) -> Iterator[np.ndarray]:
    """Yield one ``[H, W, 3]`` uint8 RGB frame at a time without duplicating the full batch."""
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
    t = int(images.shape[0])
    for i in range(t):
        frame = (
            images[i, ..., :3]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp_(0.0, 1.0)
            .mul_(255.0)
            .add_(0.5)
            .floor_()
            .to(torch.uint8)
        )
        yield np.ascontiguousarray(frame.numpy())


def _resolve_comfy_weights(weights_path: str, auto_download: bool) -> str:
    """Resolve weights from explicit path, ComfyUI/models/obssplat, cache, or verified auto-download."""
    raw = weights_path.strip()
    if raw:
        p = Path(raw).expanduser()
        if p.is_file():
            return str(p)
        if _folder_paths is not None:
            models_dir = getattr(_folder_paths, "models_dir", None)
            if models_dir:
                cand = Path(models_dir) / "obssplat" / raw
                if cand.is_file():
                    return str(cand)
        # If the user left the legacy default filename untouched and it is not in cwd,
        # fall through to ComfyUI models dir / OBSSPLAT_WEIGHTS / cache / auto-download.
        if raw != DEFAULT_FILENAME:
            return raw

    if _folder_paths is not None:
        models_dir = getattr(_folder_paths, "models_dir", None)
        if models_dir:
            cand = Path(models_dir) / "obssplat" / DEFAULT_FILENAME
            if cand.is_file():
                return str(cand)

    try:
        return str(resolve_weights(None))
    except FileNotFoundError:
        if not auto_download:
            raise
        return str(download_weights())


def _acquire_comfy_device(model) -> tuple[torch.device, bool]:
    """Ensure ObsSplat is on its target device and ComfyUI has released unused VRAM."""
    target_str = getattr(model, "_comfy_target_device", None)
    cur_dev = next(model.parameters()).device
    target_dev = torch.device(target_str) if target_str else cur_dev
    backend = getattr(model, "_comfy_backend", "auto")
    offload = bool(getattr(model, "_comfy_offload_to_cpu", False))

    if target_dev.type == "cuda":
        if _comfy_mm is not None:
            unload = getattr(_comfy_mm, "unload_all_models", None)
            if callable(unload):
                unload()
            soft_empty = getattr(_comfy_mm, "soft_empty_cache", None)
            if callable(soft_empty):
                soft_empty()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if cur_dev != target_dev:
            model.to(target_dev)
            configure_runtime(model, backend=backend)
        elif offload:
            # Refresh backend/budget settings for the current live VRAM state.
            configure_runtime(model, backend=backend)
    return target_dev, offload


def _release_comfy_device(model, target_dev: torch.device, offload: bool) -> None:
    """Clear private CUDA graph pools and optionally offload the 77 MiB model back to CPU."""
    if target_dev.type != "cuda":
        return
    graphs = getattr(model, "_encode_graphs", None)
    if graphs is not None:
        graphs.clear()
    if offload:
        model.to("cpu")
    if _comfy_mm is not None:
        soft_empty = getattr(_comfy_mm, "soft_empty_cache", None)
        if callable(soft_empty):
            soft_empty()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _stream_to_comfy_tensor(
    model,
    images: torch.Tensor,
    *,
    scale: int,
    time_scale: int,
    out_h: int,
    out_w: int,
    exposure: float | None = None,
    roi: tuple[int, int, int, int] | None = None,
    tile: int | str = "auto",
    overlap: int = 32,
    halo: int = 16,
    scene_cut: bool | str = "auto",
) -> tuple[torch.Tensor, int]:
    """Stream frames through ObsSplat into a pre-allocated CPU float32 ComfyUI IMAGE tensor."""
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
    num_in = int(images.shape[0])
    if num_in < 2:
        raise ValueError("ObsSplat requires at least 2 input frames")

    expected_out = (num_in - 1) * int(time_scale) + 1
    pbar = _comfy_utils.ProgressBar(expected_out) if _comfy_utils is not None else None

    def _on_progress(done: int) -> None:
        if _comfy_mm is not None:
            check_int = getattr(_comfy_mm, "throw_exception_if_processing_interrupted", None)
            if callable(check_int):
                check_int()
        if pbar is not None:
            pbar.update_absolute(min(done, expected_out), expected_out)

    target_dev, offload = _acquire_comfy_device(model)
    try:
        out = torch.empty((expected_out, out_h, out_w, 3), dtype=torch.float32)
        pos = 0
        extra_chunks: list[torch.Tensor] = []
        for chunk_u8 in obssplat.upscale_stream(
            model,
            _iter_uint8_frames(images),
            scale=int(scale),
            time_scale=int(time_scale),
            exposure=exposure,
            roi=roi,
            tile=tile,
            overlap=int(overlap),
            halo=int(halo),
            scene_cut=scene_cut,
            on_progress=_on_progress,
        ):
            n = int(len(chunk_u8))
            if n == 0:
                continue
            chunk_t = torch.from_numpy(np.ascontiguousarray(chunk_u8))
            if pos + n <= expected_out:
                out[pos : pos + n].copy_(chunk_t).div_(255.0)
                pos += n
            else:
                extra_chunks.append(chunk_t.float().div_(255.0))
        if extra_chunks:
            out = torch.cat([out[:pos], *extra_chunks], dim=0)
            pos = int(out.shape[0])
        elif pos != expected_out:
            out = out[:pos].contiguous()
        return out, pos
    finally:
        _release_comfy_device(model, target_dev, offload)


class ObsSplatLoader:
    """Loads ``obssplat.safetensors`` with optional LoRA merge-on-load, auto-download, and CPU offload."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("OBSSPLAT_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "weights_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path to obssplat.safetensors (leave empty to auto-resolve or download)",
                    },
                ),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
            },
            "optional": {
                "lora_path": ("STRING", {"default": ""}),
                "lora_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "backend": (
                    ["auto", "triton", "pytorch"],
                    {
                        "default": "auto",
                        "tooltip": "auto = portable Triton with PyTorch fallback; pytorch = zero Triton dependency",
                    },
                ),
                "auto_download": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Automatically download verified obssplat.safetensors if not found locally",
                    },
                ),
                "offload_to_cpu": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Offload model to CPU and clear CUDA caches between runs to save VRAM",
                    },
                ),
            },
        }

    def load(
        self,
        weights_path: str = "",
        device: str = "cuda",
        lora_path: str = "",
        lora_scale: float = 1.0,
        backend: str = "auto",
        auto_download: bool = True,
        offload_to_cpu: bool = True,
    ) -> tuple:
        resolved_weights = _resolve_comfy_weights(weights_path, bool(auto_download))
        lora_arg = lora_path.strip() or None
        dev_str = device.strip() or "cuda"
        backend_str = (backend or "auto").strip().lower()
        key = (
            resolved_weights,
            dev_str,
            lora_arg,
            round(float(lora_scale), 6),
            backend_str,
            bool(offload_to_cpu),
        )
        if key not in _MODEL_CACHE:
            model = obssplat.load_model(
                resolved_weights,
                device=dev_str,
                lora=lora_arg,
                lora_scale=float(lora_scale),
                backend=backend_str,
            )
            model._comfy_target_device = dev_str
            model._comfy_backend = backend_str
            model._comfy_offload_to_cpu = bool(offload_to_cpu)
            if dev_str.startswith("cuda") and offload_to_cpu:
                _release_comfy_device(model, torch.device(dev_str), True)
            _MODEL_CACHE[key] = model
        return (_MODEL_CACHE[key],)


class ObsSplatUpscale:
    """Constant-memory space-time video super-resolution on ComfyUI IMAGE batches."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "images": ("IMAGE",),
                "scale": ([2, 4, 6, 8], {"default": 4}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
            },
            "optional": {
                "exposure": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "scene_cut": (["auto", "on", "off"], {"default": "auto"}),
                "tile": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2048,
                        "step": 16,
                        "tooltip": "0 = Auto-select tile size from free VRAM; >0 = manual LR tile size (px)",
                    },
                ),
                "overlap": ("INT", {"default": 32, "min": 0, "max": 256, "step": 8}),
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
            },
        }

    def run(
        self,
        model,
        images: torch.Tensor,
        scale: int = 4,
        time_scale: int = 1,
        exposure: float = 0.0,
        scene_cut: str = "auto",
        tile: int = 0,
        overlap: int = 32,
        halo: int = 16,
    ) -> tuple[torch.Tensor, int]:
        if images.ndim != 4 or images.shape[-1] < 3:
            raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
        h, w = int(images.shape[1]), int(images.shape[2])
        exp_arg = float(exposure) if exposure and float(exposure) > 0.0 else None
        cut_arg: bool | str = "auto" if scene_cut == "auto" else (scene_cut == "on")
        tile_arg: int | str = "auto" if int(tile) <= 0 else int(tile)
        return _stream_to_comfy_tensor(
            model,
            images,
            scale=int(scale),
            time_scale=int(time_scale),
            out_h=h * int(scale),
            out_w=w * int(scale),
            exposure=exp_arg,
            tile=tile_arg,
            overlap=int(overlap),
            halo=int(halo),
            scene_cut=cut_arg,
        )


class ObsSplatUpscaleROI:
    """Region-of-interest zoom upscale on a ComfyUI IMAGE batch (LR coordinates Y0, X0, Y1, X1)."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "INT")
    RETURN_NAMES = ("images", "frame_count")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {
                "model": ("OBSSPLAT_MODEL",),
                "images": ("IMAGE",),
                "scale": ([2, 4, 6, 8], {"default": 8}),
                "time_scale": ("INT", {"default": 1, "min": 1, "max": 8, "step": 1}),
                "y0": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "x0": ("INT", {"default": 0, "min": 0, "max": 8192}),
                "y1": ("INT", {"default": 128, "min": 1, "max": 8192}),
                "x1": ("INT", {"default": 128, "min": 1, "max": 8192}),
            },
            "optional": {
                "halo": ("INT", {"default": 16, "min": 0, "max": 128, "step": 4}),
                "tile": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 2048,
                        "step": 16,
                        "tooltip": "0 = Auto-select tile size from free VRAM; >0 = manual LR tile size (px)",
                    },
                ),
                "overlap": ("INT", {"default": 32, "min": 0, "max": 256, "step": 8}),
            },
        }

    def run(
        self,
        model,
        images: torch.Tensor,
        scale: int = 8,
        time_scale: int = 1,
        y0: int = 0,
        x0: int = 0,
        y1: int = 128,
        x1: int = 128,
        halo: int = 16,
        tile: int = 0,
        overlap: int = 32,
    ) -> tuple[torch.Tensor, int]:
        if images.ndim != 4 or images.shape[-1] < 3:
            raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
        roi = (int(y0), int(x0), int(y1), int(x1))
        out_h = (roi[2] - roi[0]) * int(scale)
        out_w = (roi[3] - roi[1]) * int(scale)
        tile_arg: int | str = "auto" if int(tile) <= 0 else int(tile)
        return _stream_to_comfy_tensor(
            model,
            images,
            scale=int(scale),
            time_scale=int(time_scale),
            out_h=out_h,
            out_w=out_w,
            roi=roi,
            tile=tile_arg,
            overlap=int(overlap),
            halo=int(halo),
        )


NODE_CLASS_MAPPINGS = {
    "ObsSplatLoader": ObsSplatLoader,
    "ObsSplatUpscale": ObsSplatUpscale,
    "ObsSplatUpscaleROI": ObsSplatUpscaleROI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsSplatLoader": "ObsSplat Load Model (+ LoRA)",
    "ObsSplatUpscale": "ObsSplat Video Upscale",
    "ObsSplatUpscaleROI": "ObsSplat ROI Zoom Upscale",
}
