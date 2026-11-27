"""Unit tests for Stage-2 multi-object language-conditioned drawer environment, expert, and LangACTPolicy."""

from __future__ import annotations

import torch

from ur5_visuodrawer.env_lang import MAX_TEXT_LEN, OBJECT_NAMES, VOCAB_LIST, LangEnvConfig, UR5LangDrawerEnv
from ur5_visuodrawer.expert_lang import LangDrawerScriptedExpert
from ur5_visuodrawer.models.lang_act import LangACTConfig, LangACTPolicy
from ur5_visuodrawer.scene_builder_lang import build_lang_scene_xml


def test_stage2_scene_and_expert_all_three_objects() -> None:
    xml_path = build_lang_scene_xml()
    assert xml_path.exists()
    env = UR5LangDrawerEnv(LangEnvConfig(image_size=64, render_cameras=False, domain_randomization=False))
    expert = LangDrawerScriptedExpert()
    try:
        for i, name in enumerate(OBJECT_NAMES):
            obs, info = env.reset(seed=200 + i, options={"target_name": name})
            assert obs["text_tokens"].shape == (MAX_TEXT_LEN,)
            expert.reset()
            done = False
            while not done:
                act = expert.act(info)
                obs, _, term, trunc, info = env.step(act)
                done = term or trunc
            assert info["success"], f"Expert failed on {name}: {info}"
            assert not info["wrong_object_grasp"], f"Expert touched wrong object on {name}"
    finally:
        env.close()


def test_lang_act_forward_backward_and_inference() -> None:
    cfg = LangACTConfig(image_size=64, chunk_size=16, vocab_size=len(VOCAB_LIST) + 2, d_model=128, dim_feedforward=256)
    model = LangACTPolicy(cfg)
    front = torch.rand(2, 3, 64, 64)
    wrist = torch.rand(2, 3, 64, 64)
    proprio = torch.randn(2, 14)
    tokens = torch.randint(1, len(VOCAB_LIST), (2, MAX_TEXT_LEN))
    actions = torch.randn(2, 16, 4)

    out = model(front, wrist, proprio, tokens, actions)
    assert out["pred_actions"].shape == (2, 16, 4)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    model.eval()
    pred = model.predict_chunk(front, wrist, proprio, tokens)
    assert pred.shape == (2, 16, 4)
