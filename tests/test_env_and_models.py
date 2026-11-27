"""Unit tests verifying MuJoCo scene physics, scripted expert, ACT, and Diffusion Policy."""

from __future__ import annotations

import numpy as np
import torch

from ur5_visuodrawer.env import EnvConfig, UR5DrawerEnv
from ur5_visuodrawer.expert import DrawerScriptedExpert
from ur5_visuodrawer.models import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy
from ur5_visuodrawer.scene_builder import build_scene_xml


def test_scene_build_and_env_reset_step() -> None:
    xml_path = build_scene_xml()
    assert xml_path.exists()
    env = UR5DrawerEnv(EnvConfig(image_size=64, render_cameras=True, domain_randomization=True))
    try:
        obs, info = env.reset(seed=42)
        assert obs["front_rgb"].shape == (64, 64, 3)
        assert obs["wrist_rgb"].shape == (64, 64, 3)
        assert obs["proprio"].shape == (14,)
        assert obs["front_rgb"].max() > 0
        obs2, rew, term, trunc, info2 = env.step(np.zeros(4, dtype=np.float32))
        assert obs2["proprio"].shape == (14,)
        assert isinstance(rew, float)
    finally:
        env.close()


def test_expert_completes_long_horizon_drawer_task() -> None:
    env = UR5DrawerEnv(EnvConfig(image_size=64, render_cameras=False, domain_randomization=False))
    expert = DrawerScriptedExpert()
    successes = 0
    try:
        for seed in (100, 101, 102):
            _, info = env.reset(seed=seed)
            expert.reset()
            done = False
            while not done:
                act = expert.act(info)
                _, _, term, trunc, info = env.step(act)
                done = term or trunc
            if info["success"]:
                successes += 1
    finally:
        env.close()
    assert successes == 3, f"Expected 3/3 expert successes, got {successes}/3"


def test_act_forward_backward_and_inference() -> None:
    cfg = ACTConfig(image_size=64, chunk_size=16, d_model=128, dim_feedforward=256)
    model = ACTPolicy(cfg)
    front = torch.rand(2, 3, 64, 64)
    wrist = torch.rand(2, 3, 64, 64)
    proprio = torch.randn(2, 14)
    actions = torch.randn(2, 16, 4)

    out = model(front, wrist, proprio, actions)
    assert out["pred_actions"].shape == (2, 16, 4)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    model.eval()
    pred = model.predict_chunk(front, wrist, proprio)
    assert pred.shape == (2, 16, 4)


def test_diffusion_forward_backward_and_ddim_sampling() -> None:
    cfg = DiffusionConfig(image_size=64, obs_horizon=2, pred_horizon=16, down_dims=(64, 128, 256), num_inference_steps=4)
    model = DiffusionPolicy(cfg)
    front = torch.rand(2, 2, 3, 64, 64)
    wrist = torch.rand(2, 2, 3, 64, 64)
    proprio = torch.randn(2, 2, 14)
    actions = torch.randn(2, 16, 4)

    out = model.compute_loss(front, wrist, proprio, actions)
    assert torch.isfinite(out["loss"])
    out["loss"].backward()

    model.eval()
    pred = model.predict_chunk(front, wrist, proprio)
    assert pred.shape == (2, 16, 4)
