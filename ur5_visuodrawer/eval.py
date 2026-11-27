"""Closed-loop evaluation and side-by-side dual-camera MP4 recording for ACT, Diffusion Policy, and Expert."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from tqdm import tqdm

from .env import EnvConfig, UR5DrawerEnv
from .expert import DrawerScriptedExpert
from .models import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy


def load_policy(ckpt_path: Path, device: torch.device) -> tuple[str, torch.nn.Module, dict[str, np.ndarray], dict[str, Any], str]:
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    method = payload["method"]
    camera_mode = payload.get("camera_mode", "dual")
    cfg_dict = payload["cfg"]
    if method == "act":
        model: torch.nn.Module = ACTPolicy(ACTConfig(**cfg_dict)).to(device)
    elif method == "diffusion":
        model = DiffusionPolicy(DiffusionConfig(**cfg_dict)).to(device)
    else:
        raise ValueError(f"Unknown method in checkpoint: {method}")
    model.load_state_dict(payload["state_dict"])
    model.eval()
    norm_stats = {k: np.asarray(v, dtype=np.float32) for k, v in payload["norm_stats"].items()}
    return method, model, norm_stats, cfg_dict, camera_mode


def evaluate_policy(
    ckpt_path: Path | None,
    out_dir: Path,
    num_episodes: int = 20,
    seed_start: int = 50000,
    domain_randomization: bool = False,
    cam_jitter_m: float = 0.0,
    device_str: str = "cuda:0",
    action_horizon: int = 8,
    save_videos: int = 3,
    use_expert: bool = False,
) -> dict[str, Any]:
    """Run closed-loop rollouts and save per-episode stats + dual-camera MP4 videos."""
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    if save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    method = "expert"
    camera_mode = "dual"
    model = None
    norm_stats: dict[str, np.ndarray] = {}
    image_size = 128
    obs_horizon = 1

    if not use_expert:
        assert ckpt_path is not None
        method, model, norm_stats, cfg_dict, camera_mode = load_policy(ckpt_path, device)
        image_size = int(cfg_dict.get("image_size", 128))
        obs_horizon = int(cfg_dict.get("obs_horizon", 1))

    env_cfg = EnvConfig(
        image_size=image_size,
        render_cameras=True,
        domain_randomization=domain_randomization,
        dr_visual=domain_randomization,
        dr_physics=domain_randomization,
        cam_jitter_m=cam_jitter_m,
    )
    env = UR5DrawerEnv(env_cfg)
    expert = DrawerScriptedExpert(max_delta_xyz=env_cfg.max_delta_xyz)

    results: list[dict[str, Any]] = []
    try:
        for i in tqdm(range(num_episodes), desc=f"Eval {method} (DR={domain_randomization})"):
            ep_seed = seed_start + i
            obs, info = env.reset(seed=ep_seed)
            expert.reset()

            obs_buf: deque[dict[str, np.ndarray]] = deque(maxlen=obs_horizon)
            for _ in range(obs_horizon):
                obs_buf.append(obs)

            action_queue: deque[np.ndarray] = deque()
            frames: list[np.ndarray] = []
            record = i < save_videos

            done = False
            while not done:
                if record:
                    frames.append(env.render_video_frame())

                if use_expert:
                    act = expert.act(info)
                else:
                    if len(action_queue) == 0:
                        chunk = _infer_chunk(method, model, obs_buf, norm_stats, device, camera_mode)
                        for a in chunk[:action_horizon]:
                            action_queue.append(a)
                    act = action_queue.popleft()

                obs, _, terminated, truncated, info = env.step(act)
                obs_buf.append(obs)
                done = terminated or truncated

            if record:
                frames.append(env.render_video_frame())
                tag = "ok" if info["success"] else "fail"
                vid_path = video_dir / f"{method}_seed{ep_seed}_{tag}.mp4"
                imageio.mimsave(vid_path, frames, fps=20)

            results.append(
                {
                    "seed": ep_seed,
                    "steps": int(info["step"]),
                    "opened": bool(info["opened"]),
                    "grasped": bool(info["grasped"]),
                    "placed_in_drawer": bool(info["placed_in_drawer"]),
                    "closed": bool(info["closed"]),
                    "success": bool(info["success"]),
                    "final_drawer_qpos": round(float(info["drawer_qpos"]), 4),
                }
            )
    finally:
        env.close()

    n = max(1, len(results))
    summary = {
        "method": method,
        "camera_mode": camera_mode,
        "domain_randomization": domain_randomization,
        "cam_jitter_m": cam_jitter_m,
        "num_episodes": len(results),
        "opened_rate": sum(r["opened"] for r in results) / n,
        "grasped_rate": sum(r["grasped"] for r in results) / n,
        "placed_rate": sum(r["placed_in_drawer"] for r in results) / n,
        "closed_rate": sum(r["closed"] for r in results) / n,
        "success_rate": sum(r["success"] for r in results) / n,
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "episodes": results,
    }
    (out_dir / f"eval_{method}_dr{int(domain_randomization)}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def _infer_chunk(
    method: str,
    model: torch.nn.Module,
    obs_buf: deque[dict[str, np.ndarray]],
    norm_stats: dict[str, np.ndarray],
    device: torch.device,
    camera_mode: str = "dual",
) -> np.ndarray:
    p_mean, p_std = norm_stats["proprio_mean"], norm_stats["proprio_std"]
    a_mean, a_std = norm_stats["action_mean"], norm_stats["action_std"]

    if method == "act":
        o = obs_buf[-1]
        front = torch.from_numpy(o["front_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        wrist = torch.zeros_like(front) if camera_mode == "front_only" else torch.from_numpy(o["wrist_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
        proprio = torch.from_numpy((o["proprio"] - p_mean) / p_std).float().unsqueeze(0).to(device)
        pred = model.predict_chunk(front, wrist, proprio)[0].cpu().numpy()
    else:
        fronts = np.stack([o["front_rgb"] for o in obs_buf], axis=0)
        wrists = np.stack([o["wrist_rgb"] for o in obs_buf], axis=0)
        proprios = np.stack([(o["proprio"] - p_mean) / p_std for o in obs_buf], axis=0)
        front = torch.from_numpy(fronts).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255.0
        wrist = torch.zeros_like(front) if camera_mode == "front_only" else torch.from_numpy(wrists).permute(0, 3, 1, 2).float().unsqueeze(0).to(device) / 255.0
        proprio = torch.from_numpy(proprios).float().unsqueeze(0).to(device)
        pred = model.predict_chunk(front, wrist, proprio)[0].cpu().numpy()

    actions = pred * a_std + a_mean
    return np.clip(actions, -1.0, 1.0).astype(np.float32)
