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
