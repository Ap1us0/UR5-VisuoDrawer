"""Unit tests for Stage-3 Pretrained CLIP-VLA and Gradio Web UI."""

from __future__ import annotations

import torch

from ur5_visuodrawer.models.clip_vla import CLIPVLAConfig, CLIPVLAPolicy
from ur5_visuodrawer.web_ui import build_demo


def test_clip_vla_forward_backward_and_inference() -> None:
    cfg = CLIPVLAConfig(image_size=64, chunk_size=16, d_model=128, dim_feedforward=256)
    model = CLIPVLAPolicy(cfg)
    front = torch.rand(2, 3, 64, 64)
    wrist = torch.rand(2, 3, 64, 64)
    proprio = torch.randn(2, 14)
    clip_emb = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
    actions = torch.randn(2, 16, 4)

    out = model(front, wrist, proprio, clip_emb, actions)
    assert out["pred_actions"].shape == (2, 16, 4)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    model.eval()
    pred = model.predict_chunk(front, wrist, proprio, clip_emb)
    assert pred.shape == (2, 16, 4)


def test_web_ui_builds_cleanly() -> None:
    demo = build_demo()
    assert demo is not None


def test_clip_prototype_grounding_accepts_known_and_rejects_ood() -> None:
    import os
    from pathlib import Path
    from ur5_visuodrawer.models.clip_vla import CLIPTextEmbedder

    hf_cache = Path("D:/UR5-VisuoDrawer/.hf_cache")
    if hf_cache.exists():
        os.environ.setdefault("HF_HOME", str(hf_cache))

    emb = CLIPTextEmbedder(prototype_grounding=True, device="cpu")
    ok_red = emb.ground_instruction("put the crimson box in the drawer")
    ok_green = emb.ground_instruction("put the emerald pillar inside the drawer")
    ood_banana = emb.ground_instruction("put the yellow banana in the drawer")
    ood_mug = emb.ground_instruction("grab the purple mug and store it")

    assert ok_red["accepted"] and ok_red["matched_anchor"] == "a red cube block"
    assert ok_green["accepted"] and ok_green["matched_anchor"] == "a green cylinder"
    assert not ood_banana["accepted"] and ood_banana["matched_anchor"] is None
    assert not ood_mug["accepted"] and ood_mug["matched_anchor"] is None
