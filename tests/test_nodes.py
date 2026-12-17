"""Unit tests for ComfyUI-ObsSplat node registration, roundtrip inference, and bundled workflows."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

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
    save_weights(w_path, model.state_dict(), cfg, version="0.1.1-test")

    lcfg = LoraConfig(enabled=True, rank=4, alpha=4.0, targets=("decoder",))
    inject_lora(model, lcfg)
    lo_path = tmp_path / "tiny.lora.safetensors"
    save_lora(lo_path, lora_state_dict(model), lcfg, cfg, version="0.1.1-test+lora")
    return w_path, lo_path


def test_comfyui_pack_mappings_and_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pack = _load_pack()
    nodes_mod = sys.modules["comfyui_obssplat_pkg.nodes"]

    assert set(pack.NODE_CLASS_MAPPINGS) == {"ObsSplatLoader", "ObsSplatUpscale", "ObsSplatUpscaleROI"}
    assert set(pack.NODE_DISPLAY_NAME_MAPPINGS) == set(pack.NODE_CLASS_MAPPINGS)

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

    out_imgs, count = pack.ObsSplatUpscale().run(model, imgs, scale=2, time_scale=2, scene_cut="off", tile=0)
    assert count == 5 and out_imgs.shape == (5, 32, 32, 3)
    assert out_imgs.dtype == torch.float32
    assert float(out_imgs.min()) >= 0.0 and float(out_imgs.max()) <= 1.0
    assert progress_calls and progress_calls[-1] == (5, 5)
    assert len(interrupt_checks) >= 1

    roi_imgs, roi_count = pack.ObsSplatUpscaleROI().run(
        model, imgs, scale=2, time_scale=1, y0=4, x0=4, y1=12, x1=16, tile=0
    )
    assert roi_count == 3 and roi_imgs.shape == (3, 16, 24, 3)


def test_example_workflows_and_pyproject_metadata():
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
        assert isinstance(data.get("nodes"), list) and len(data["nodes"]) >= 3
        assert isinstance(data.get("links"), list) and len(data["links"]) >= 2
        node_types = {n["type"] for n in data["nodes"]}
        assert "ObsSplatLoader" in node_types
        assert node_types.intersection({"ObsSplatUpscale", "ObsSplatUpscaleROI"})
        for nt in node_types:
            if nt.startswith("ObsSplat"):
                assert nt in pack.NODE_CLASS_MAPPINGS
