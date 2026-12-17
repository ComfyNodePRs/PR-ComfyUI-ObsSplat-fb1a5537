"""ComfyUI custom nodes wrapping ObsSplat constant-memory streaming inference and LoRA merge-on-load.

Integrates with ``comfy.model_management``, ``comfy.utils.ProgressBar``, and ``folder_paths``
when running inside ComfyUI while remaining directly callable in standalone Python/pytest.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path

import cv2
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
        # Never mutate the caller's ComfyUI IMAGE tensor in-place (ComfyUI caches node outputs).
        frame = (
            images[i, ..., :3]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .clamp(0.0, 1.0)
            .mul(255.0)
            .add(0.5)
            .floor()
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


def _gaussian_smooth_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    """Reflect-padded 1D Gaussian smoothing along axis 0 (no boundary drift)."""
    n = arr.shape[0]
    r = min(int(radius), max(0, n - 1))
    if r <= 0:
        return arr.copy()
    sigma = max(1.0, r / 2.0)
    k = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 * (k / sigma) ** 2)
    w /= w.sum()
    padded = np.pad(arr, ((r, r), (0, 0)), mode="reflect")
    out = np.empty_like(arr, dtype=np.float64)
    for col in range(arr.shape[1]):
        out[:, col] = np.convolve(padded[:, col], w, mode="valid")
    return out


def _required_crop_zoom(dx: float, dy: float, da: float, hw: float, hh: float) -> float:
    """Minimum center zoom factor >= 1.0 that keeps all 4 output corners inside the source frame."""
    if hw <= 0.0 or hh <= 0.0:
        return 1.0
    ca, sa = abs(math.cos(da)), abs(math.sin(da))
    rx = abs(dx * math.cos(da) + dy * math.sin(da))
    ry = abs(-dx * math.sin(da) + dy * math.cos(da))
    avail_x = hw - rx
    avail_y = hh - ry
    if avail_x <= 1e-3 or avail_y <= 1e-3:
        return float("inf")
    zx = (hw * ca + hh * sa) / avail_x
    zy = (hw * sa + hh * ca) / avail_y
    return max(1.0, zx, zy)


def _clamp_transform_for_zoom(
    dx: float, dy: float, da: float, hw: float, hh: float, max_zoom: float
) -> tuple[float, float, float, float]:
    """Scale down (dx, dy, da) smoothly if needed so required zoom never exceeds ``max_zoom``."""
    z = _required_crop_zoom(dx, dy, da, hw, hh)
    if z <= max_zoom:
        return dx, dy, da, z
    lo, hi = 0.0, 1.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if _required_crop_zoom(dx * mid, dy * mid, da * mid, hw, hh) <= max_zoom:
            lo = mid
        else:
            hi = mid
    z_clamped = _required_crop_zoom(dx * lo, dy * lo, da * lo, hw, hh)
    return dx * lo, dy * lo, da * lo, min(z_clamped, max_zoom)


def _detect_shot_boundaries(luma_diffs: np.ndarray, threshold: float, lookahead: int = 6) -> list[int]:
    """Return shot start indices (always beginning with 0), matching ObsSplat's cut detector."""
    t = len(luma_diffs)
    starts = [0]
    for i in range(1, t):
        lo = max(1, i - lookahead)
        hi = min(t, i + lookahead + 1)
        nb = [luma_diffs[j] for j in range(lo, hi) if j != i]
        med = float(np.median(nb)) if nb else 0.0
        if luma_diffs[i] > max(threshold, 6.0 * med):
            starts.append(i)
    return starts


def stabilize_video_frames(
    images: torch.Tensor,
    *,
    smoothing_radius: int = 15,
    strength: float = 0.85,
    border_mode: str = "auto_crop_zoom",
    max_zoom: float = 1.15,
    stabilize_rotation: bool = True,
    scene_cut: str = "auto",
    scene_cut_threshold: float = 18.0,
) -> tuple[torch.Tensor, float]:
    """Scene-cut-aware optical-flow video stabilization for ComfyUI ``IMAGE`` batches ``[T, H, W, C]``."""
    if images.ndim != 4 or images.shape[-1] < 3:
        raise ValueError(f"expected ComfyUI IMAGE tensor [T, H, W, 3], got {tuple(images.shape)}")
    t, h, w = int(images.shape[0]), int(images.shape[1]), int(images.shape[2])
    if t < 3 or strength <= 0.0 or min(h, w) < 16:
        return images[..., :3].detach().to(device="cpu", dtype=torch.float32), 1.0

    pbar = _comfy_utils.ProgressBar(t * 2) if _comfy_utils is not None else None

    # Downscale grayscale analysis copy to <= 640 px wide for fast, noise-resistant LK tracking.
    est_w = min(w, 640)
    est_h = max(16, int(round(h * est_w / w)))
    scale_x = w / float(est_w)
    scale_y = h / float(est_h)
    cx, cy = (w - 1) * 0.5, (h - 1) * 0.5
    hw, hh = cx, cy
    thumb_w = max(8, int(round(w * 64.0 / max(1, h))))

    deltas = np.zeros((t, 3), dtype=np.float64)  # (dx, dy, da) around frame center
    luma_diffs = np.zeros(t, dtype=np.float64)

    prev_gray: np.ndarray | None = None
    prev_thumb: np.ndarray | None = None
    lk_params = {
        "winSize": (21, 21),
        "maxLevel": 3,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    }

    for i in range(t):
        if _comfy_mm is not None and hasattr(_comfy_mm, "throw_exception_if_processing_interrupted"):
            _comfy_mm.throw_exception_if_processing_interrupted()
        rgb_f = images[i, ..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
        gray_u8 = np.clip(
            (0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]) * 255.0 + 0.5,
            0.0,
            255.0,
        ).astype(np.uint8)
        thumb = cv2.resize(gray_u8, (thumb_w, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        gray = (
            cv2.resize(gray_u8, (est_w, est_h), interpolation=cv2.INTER_AREA)
            if (est_w != w or est_h != h)
            else gray_u8
        )

        if prev_gray is not None and prev_thumb is not None:
            luma_diffs[i] = float(np.mean(np.abs(thumb - prev_thumb)))
            pts = cv2.goodFeaturesToTrack(
                prev_gray,
                maxCorners=300,
                qualityLevel=0.01,
                minDistance=max(8, est_w // 32),
                blockSize=5,
            )
            if pts is not None and len(pts) >= 8:
                p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, pts, None, **lk_params)
                if p1 is not None and st_fwd is not None:
                    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, p1, None, **lk_params)
                    fb_err = (
                        np.linalg.norm(pts - p0_back, axis=2).reshape(-1)
                        if p0_back is not None
                        else np.full(len(pts), 99.0)
                    )
                    ok = (
                        (st_fwd.reshape(-1) == 1)
                        & (st_bwd.reshape(-1) == 1 if st_bwd is not None else False)
                        & (fb_err < 1.5)
                    )
                    if int(ok.sum()) >= 8:
                        src_pts = pts[ok].reshape(-1, 2)
                        dst_pts = p1[ok].reshape(-1, 2)
                        # Scale tracked coordinates into full-res pixel space before fitting.
                        src_pts = np.stack([src_pts[:, 0] * scale_x, src_pts[:, 1] * scale_y], axis=1)
                        dst_pts = np.stack([dst_pts[:, 0] * scale_x, dst_pts[:, 1] * scale_y], axis=1)
                        mat, inliers = cv2.estimateAffinePartial2D(
                            src_pts,
                            dst_pts,
                            method=cv2.RANSAC,
                            ransacReprojThreshold=2.5,
                            maxIters=2000,
                            confidence=0.99,
                        )
                        if mat is not None and (inliers is None or int(inliers.sum()) >= 6):
                            da = math.atan2(float(mat[1, 0]), float(mat[0, 0]))
                            # Decompose translation at the frame center so rotation & shift stay decoupled.
                            center_mapped_x = float(mat[0, 0] * cx + mat[0, 1] * cy + mat[0, 2])
                            center_mapped_y = float(mat[1, 0] * cx + mat[1, 1] * cy + mat[1, 2])
                            dx = center_mapped_x - cx
                            dy = center_mapped_y - cy
                            if abs(da) < 0.25 and math.hypot(dx, dy) < 0.25 * max(w, h):
                                deltas[i, 0] = dx
                                deltas[i, 1] = dy
                                deltas[i, 2] = da if stabilize_rotation else 0.0

        prev_gray = gray
        prev_thumb = thumb
        if pbar is not None:
            pbar.update_absolute(i + 1, t * 2)

    # Smooth cumulative trajectory independently inside each shot.
    shot_starts = (
        _detect_shot_boundaries(luma_diffs, float(scene_cut_threshold)) if scene_cut == "auto" else [0]
    )
    shot_ends = shot_starts[1:] + [t]
    corrections = np.zeros((t, 3), dtype=np.float64)
    for s0, s1 in zip(shot_starts, shot_ends, strict=True):
        if s1 - s0 < 3:
            continue
        shot_deltas = deltas[s0:s1].copy()
        shot_deltas[0] = 0.0
        traj = np.cumsum(shot_deltas, axis=0)
        smooth = _gaussian_smooth_1d(traj, int(smoothing_radius))
        corrections[s0:s1] = float(strength) * (smooth - traj)

    # Compute single border-free zoom factor (with smooth per-frame clamping at max_zoom).
    crop_zoom = 1.0
    if border_mode == "auto_crop_zoom":
        z_cap = max(1.0, float(max_zoom))
        for i in range(t):
            dx, dy, da, z_i = _clamp_transform_for_zoom(
                float(corrections[i, 0]),
                float(corrections[i, 1]),
                float(corrections[i, 2]),
                hw,
                hh,
                z_cap,
            )
            corrections[i, 0], corrections[i, 1], corrections[i, 2] = dx, dy, da
            if z_i > crop_zoom:
                crop_zoom = z_i
        if crop_zoom > 1.0:
            crop_zoom = min(z_cap, crop_zoom + 1e-3)

    cv_border = {
        "auto_crop_zoom": cv2.BORDER_REFLECT_101,
        "reflect": cv2.BORDER_REFLECT_101,
        "replicate": cv2.BORDER_REPLICATE,
        "black": cv2.BORDER_CONSTANT,
    }.get(border_mode, cv2.BORDER_REFLECT_101)

    out = torch.empty((t, h, w, 3), dtype=torch.float32)
    for i in range(t):
        if _comfy_mm is not None and hasattr(_comfy_mm, "throw_exception_if_processing_interrupted"):
            _comfy_mm.throw_exception_if_processing_interrupted()
        dx, dy, da = float(corrections[i, 0]), float(corrections[i, 1]), float(corrections[i, 2])
        frame_f = images[i, ..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0).numpy()
        if abs(dx) < 1e-4 and abs(dy) < 1e-4 and abs(da) < 1e-6 and abs(crop_zoom - 1.0) < 1e-5:
            out[i] = torch.from_numpy(frame_f)
        else:
            ca = math.cos(da) * crop_zoom
            sa = math.sin(da) * crop_zoom
            tx = cx + crop_zoom * dx - (ca * cx - sa * cy)
            ty = cy + crop_zoom * dy - (sa * cx + ca * cy)
            mat = np.array([[ca, -sa, tx], [sa, ca, ty]], dtype=np.float32)
            warped = cv2.warpAffine(
                frame_f,
                mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv_border,
                borderValue=(0.0, 0.0, 0.0),
            )
            np.clip(warped, 0.0, 1.0, out=warped)
            out[i] = torch.from_numpy(warped)
        if pbar is not None:
            pbar.update_absolute(t + i + 1, t * 2)

    return out, float(round(crop_zoom, 4))


class ObsSplatStabilize:
    """Scene-cut-aware video stabilization designed to run AFTER ObsSplat upscale/interpolation."""

    CATEGORY = "video/ObsSplat"
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "crop_zoom")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
            },
            "optional": {
                "enabled": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Master on/off switch for stabilization (off = zero-copy passthrough; leave off for videos with static text/subtitles)",
                    },
                ),
                "smoothing_radius": (
                    "INT",
                    {
                        "default": 15,
                        "min": 1,
                        "max": 90,
                        "step": 1,
                        "tooltip": "Gaussian trajectory smoothing half-window in frames (higher = smoother)",
                    },
                ),
                "strength": (
                    "FLOAT",
                    {
                        "default": 0.85,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "0.0 = original handheld motion, 1.0 = full smoothed trajectory",
                    },
                ),
                "border_mode": (
                    ["auto_crop_zoom", "reflect", "replicate", "black"],
                    {
                        "default": "auto_crop_zoom",
                        "tooltip": "auto_crop_zoom applies a single minimal zoom to hide border gaps",
                    },
                ),
                "max_zoom": (
                    "FLOAT",
                    {
                        "default": 1.15,
                        "min": 1.0,
                        "max": 1.5,
                        "step": 0.01,
                        "tooltip": "Max center zoom in auto_crop_zoom mode (keeps edges border-free)",
                    },
                ),
                "stabilize_rotation": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Compensate camera roll when enabled=true (use 'enabled' above to turn stabilization off completely)",
                    },
                ),
                "scene_cut": (
                    ["auto", "off"],
                    {
                        "default": "auto",
                        "tooltip": "Reset camera trajectory at hard scene cuts",
                    },
                ),
                "scene_cut_threshold": (
                    "FLOAT",
                    {"default": 18.0, "min": 5.0, "max": 80.0, "step": 1.0},
                ),
            },
        }

    def run(
        self,
        images: torch.Tensor,
        enabled: bool = True,
        smoothing_radius: int = 15,
        strength: float = 0.85,
        border_mode: str = "auto_crop_zoom",
        max_zoom: float = 1.15,
        stabilize_rotation: bool = True,
        scene_cut: str = "auto",
        scene_cut_threshold: float = 18.0,
    ) -> tuple[torch.Tensor, float]:
        if not enabled:
            return images, 1.0
        return stabilize_video_frames(
            images,
            smoothing_radius=int(smoothing_radius),
            strength=float(strength),
            border_mode=str(border_mode),
            max_zoom=float(max_zoom),
            stabilize_rotation=bool(stabilize_rotation),
            scene_cut=str(scene_cut),
            scene_cut_threshold=float(scene_cut_threshold),
        )


NODE_CLASS_MAPPINGS = {
    "ObsSplatLoader": ObsSplatLoader,
    "ObsSplatStabilize": ObsSplatStabilize,
    "ObsSplatUpscale": ObsSplatUpscale,
    "ObsSplatUpscaleROI": ObsSplatUpscaleROI,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ObsSplatLoader": "ObsSplat Load Model (+ LoRA)",
    "ObsSplatStabilize": "ObsSplat Video Stabilize",
    "ObsSplatUpscale": "ObsSplat Video Upscale",
    "ObsSplatUpscaleROI": "ObsSplat ROI Zoom Upscale",
}
