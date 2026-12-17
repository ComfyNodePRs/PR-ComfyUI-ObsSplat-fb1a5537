"""Unit tests for ComfyUI-ObsSplat node registration, stabilization, inference, and workflows."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from obssplat.lora import LoraConfig, inject_lora, lora_state_dict, save_lora
from obssplat.models.config import ObsSplatConfig
from obssplat.models.obssplat import ObsSplat
from obssplat.weights import save_weights

ROOT = Path(__file__).resolve().parents[1]


def _load_pack():
    """Load the custom node package the same way ComfyUI imports custom_nodes/<PackName>."""
    pkg_name = "comfyui_obssplat_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _tiny_weights_and_lora(tmp_path: Path) -> tuple[Path, Path]:
    torch.manual_seed(0)
    cfg = ObsSplatConfig(
        raft_iters=1,
        feat_ch=16,
        num_knots=4,
        vis_knots=4,
        motion_width=16,
        motion_depth=1,
        payload_ch=8,
        fusion_embed=16,
        decoder_width=32,
        decoder_blocks=1,
        scale_head="learned",
        exposure_cond="global",
        render_chunk=4,
    )
    model = ObsSplat(cfg)
    w_path = tmp_path / "tiny.safetensors"
    save_weights(w_path, model.state_dict(), cfg, version="0.1.2-test")

    lcfg = LoraConfig(enabled=True, rank=4, alpha=4.0, targets=("decoder",))
    inject_lora(model, lcfg)
    lo_path = tmp_path / "tiny.lora.safetensors"
    save_lora(lo_path, lora_state_dict(model), lcfg, cfg, version="0.1.2-test+lora")
    return w_path, lo_path


def _measure_mean_frame_diff(batch: torch.Tensor) -> float:
    # Interior crop avoids border interpolation differences when measuring camera jitter.
    inner = batch[:, 24:-24, 24:-24, :]
    return float((inner[1:] - inner[:-1]).abs().mean().item())


def test_comfyui_pack_mappings_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _load_pack()
    nodes_mod = sys.modules["comfyui_obssplat_pkg.nodes"]

    expected_nodes = {
        "ObsSplatLoader",
        "ObsSplatStabilize",
        "ObsSplatUpscale",
        "ObsSplatUpscaleROI",
    }
    assert set(pack.NODE_CLASS_MAPPINGS) == expected_nodes
    assert set(pack.NODE_DISPLAY_NAME_MAPPINGS) == expected_nodes

    progress_calls: list[tuple[int, int]] = []
    interrupt_checks: list[int] = []

    class _FakeProgress:
        def __init__(self, total: int):
            self.total = total

        def update_absolute(self, value: int, total: int | None = None):
            progress_calls.append((value, total or self.total))

    class _FakeUtils:
        ProgressBar = _FakeProgress

    class _FakeMM:
        @staticmethod
        def throw_exception_if_processing_interrupted():
            interrupt_checks.append(1)

    monkeypatch.setattr(nodes_mod, "_comfy_utils", _FakeUtils)
    monkeypatch.setattr(nodes_mod, "_comfy_mm", _FakeMM)

    w_path, lo_path = _tiny_weights_and_lora(tmp_path)
    (model,) = pack.ObsSplatLoader().load(
        str(w_path), device="cpu", lora_path=str(lo_path), lora_scale=0.8, backend="pytorch"
    )
    imgs = torch.rand(3, 16, 16, 3, dtype=torch.float32)
    imgs_orig = imgs.clone()

    out_imgs, count = pack.ObsSplatUpscale().run(model, imgs, scale=2, time_scale=2, scene_cut="off", tile=0)
    # Regression guard: must never mutate ComfyUI's cached IMAGE tensor in-place.
    assert torch.equal(imgs, imgs_orig)
    assert count == 5 and out_imgs.shape == (5, 32, 32, 3)
    assert out_imgs.dtype == torch.float32
    assert float(out_imgs.min()) >= 0.0 and float(out_imgs.max()) <= 1.0
    assert progress_calls and progress_calls[-1] == (5, 5)
    assert len(interrupt_checks) >= 1

    roi_imgs, roi_count = pack.ObsSplatUpscaleROI().run(
        model, imgs, scale=2, time_scale=1, y0=4, x0=4, y1=12, x1=16, tile=0
    )
    assert roi_count == 3 and roi_imgs.shape == (3, 16, 24, 3)


def test_stabilize_reduces_camera_jitter_handles_cuts_and_bypass(monkeypatch: pytest.MonkeyPatch):
    pack = _load_pack()
    nodes_mod = sys.modules["comfyui_obssplat_pkg.nodes"]

    progress_calls: list[tuple[int, int]] = []

    class _FakeProgress:
        def __init__(self, total: int):
            self.total = total

        def update_absolute(self, value: int, total: int | None = None):
            progress_calls.append((value, total or self.total))

    class _FakeUtils:
        ProgressBar = _FakeProgress

    monkeypatch.setattr(nodes_mod, "_comfy_utils", _FakeUtils)

    # Build a rich textured canvas with high-contrast features for reliable LK corner tracking.
    rng = np.random.default_rng(42)
    h, w = 160, 224
    pad = 32
    canvas = np.full((h + 2 * pad, w + 2 * pad, 3), 0.15, dtype=np.float32)
    for _ in range(180):
        x0 = int(rng.integers(4, w + 2 * pad - 20))
        y0 = int(rng.integers(4, h + 2 * pad - 20))
        bw = int(rng.integers(6, 18))
        bh = int(rng.integers(6, 18))
        col = rng.uniform(0.3, 1.0, size=3).astype(np.float32)
        canvas[y0 : y0 + bh, x0 : x0 + bw] = col
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)

    # Generate 24 frames with strong alternating high-frequency shake (+/- 5 px)
    frames = []
    for i in range(24):
        sx = 5.0 * math.sin(i * 1.9)
        sy = 4.0 * math.cos(i * 2.3)
        mat = np.array([[1.0, 0.0, -(pad + sx)], [0.0, 1.0, -(pad + sy)]], dtype=np.float32)
        crop = cv2.warpAffine(canvas, mat, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        frames.append(np.clip(crop, 0.0, 1.0))
    shaky = torch.from_numpy(np.stack(frames, axis=0))

    # 1. Bypass mode returns exact tensor and zoom=1.0
    bypassed, z_off = pack.ObsSplatStabilize().run(shaky, enabled=False)
    assert bypassed is shaky and z_off == 1.0

    # 2. Active stabilization dramatically reduces frame-to-frame motion and stays border-free
    stab, zoom = pack.ObsSplatStabilize().run(
        shaky,
        enabled=True,
        smoothing_radius=12,
        strength=1.0,
        border_mode="auto_crop_zoom",
        max_zoom=1.20,
        stabilize_rotation=True,
        scene_cut="auto",
    )
    assert stab.shape == shaky.shape and stab.dtype == torch.float32
    assert 1.0 < zoom <= 1.20
    assert float(stab.min()) >= 0.0 and float(stab.max()) <= 1.0
    # Verify no black border bars along any edge
    assert float(stab[:, 0, :, :].mean()) > 0.1
    assert float(stab[:, -1, :, :].mean()) > 0.1
    assert float(stab[:, :, 0, :].mean()) > 0.1
    assert float(stab[:, :, -1, :].mean()) > 0.1
    raw_diff = _measure_mean_frame_diff(shaky)
    stab_diff = _measure_mean_frame_diff(stab)
    assert stab_diff < raw_diff * 0.45, (
        f"expected strong jitter drop: raw={raw_diff:.4f}, stab={stab_diff:.4f}"
    )
    assert progress_calls and progress_calls[-1] == (48, 48)

    # 3. Hard scene cut: second half inverted/bright scene resets trajectory cleanly
    cut_clip = torch.cat([shaky[:12], 1.0 - shaky[12:] * 0.5], dim=0)
    cut_stab, cut_zoom = pack.ObsSplatStabilize().run(cut_clip, enabled=True, scene_cut="auto")
    assert cut_stab.shape == cut_clip.shape and 1.0 <= cut_zoom <= 1.15


def test_example_workflows_wire_stabilize_after_upscale():
    pack = _load_pack()
    wf_dir = ROOT / "example_workflows"
    expected = {
        "obssplat_video_upscale_core.json",
        "obssplat_video_upscale_vhs.json",
        "obssplat_roi_zoom_vhs.json",
    }
    found = {p.name for p in wf_dir.glob("*.json")}
    assert expected.issubset(found)

    for name in sorted(expected):
        data = json.loads((wf_dir / name).read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in data["nodes"]}
        node_types = {n["type"] for n in data["nodes"]}
        assert "ObsSplatLoader" in node_types
        assert "ObsSplatStabilize" in node_types
        assert node_types.intersection({"ObsSplatUpscale", "ObsSplatUpscaleROI"})
        for nt in node_types:
            if nt.startswith("ObsSplat"):
                assert nt in pack.NODE_CLASS_MAPPINGS

        # Verify ObsSplatUpscale / ROI feeds directly into ObsSplatStabilize (HR stabilization preserves LR sub-pixel detail)
        upscale_to_stab = False
        for _lid, src_id, _src_slot, dst_id, _dst_slot, ltype in data["links"]:
            if ltype == "IMAGE":
                src_t = nodes_by_id[src_id]["type"]
                dst_t = nodes_by_id[dst_id]["type"]
                if src_t in ("ObsSplatUpscale", "ObsSplatUpscaleROI") and dst_t == "ObsSplatStabilize":
                    upscale_to_stab = True
        assert upscale_to_stab, f"{name} must wire ObsSplatStabilize AFTER ObsSplatUpscale/ROI"
        stab_nodes = [n for n in data["nodes"] if n["type"] == "ObsSplatStabilize"]
        assert stab_nodes and stab_nodes[0]["widgets_values"][0] is False, (
            f"{name} should default ObsSplatStabilize enabled=False so non-shaky / overlay clips are untouched"
        )
