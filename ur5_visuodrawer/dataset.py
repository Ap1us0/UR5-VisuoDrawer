"""HDF5 demonstration dataset collection, normalization, and PyTorch Dataset for ACT & Diffusion Policy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from .env import EnvConfig, UR5DrawerEnv
from .expert import DrawerScriptedExpert


def collect_demonstrations(
    output_path: Path,
    num_episodes: int = 80,
    seed_start: int = 10000,
    domain_randomization: bool = True,
    image_size: int = 128,
    max_attempts: int | None = None,
) -> dict[str, Any]:
    """Collect verified physically successful expert demonstrations into a single HDF5 file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = EnvConfig(
        image_size=image_size,
        render_cameras=True,
        domain_randomization=domain_randomization,
        dr_visual=domain_randomization,
        dr_physics=domain_randomization,
    )
    env = UR5DrawerEnv(cfg)
    expert = DrawerScriptedExpert(max_delta_xyz=cfg.max_delta_xyz)

    max_tries = max_attempts or int(num_episodes * 1.5) + 10
    front_list: list[np.ndarray] = []
    wrist_list: list[np.ndarray] = []
    proprio_list: list[np.ndarray] = []
    action_list: list[np.ndarray] = []
    episode_ends: list[int] = []

    success_count = 0
    attempts = 0
    total_steps = 0

    pbar = tqdm(total=num_episodes, desc="Collecting expert demos")
    try:
        while success_count < num_episodes and attempts < max_tries:
            ep_seed = seed_start + attempts
            attempts += 1
            obs, info = env.reset(seed=ep_seed)
            expert.reset()

            ep_front, ep_wrist, ep_proprio, ep_act = [], [], [], []
            done = False
            while not done:
                act = expert.act(info)
                ep_front.append(obs["front_rgb"])
                ep_wrist.append(obs["wrist_rgb"])
                ep_proprio.append(obs["proprio"])
                ep_act.append(act)

                obs, _, terminated, truncated, info = env.step(act)
                done = terminated or truncated

            if info.get("success", False):
                front_list.append(np.asarray(ep_front, dtype=np.uint8))
                wrist_list.append(np.asarray(ep_wrist, dtype=np.uint8))
                proprio_list.append(np.asarray(ep_proprio, dtype=np.float32))
                action_list.append(np.asarray(ep_act, dtype=np.float32))
                total_steps += len(ep_act)
                episode_ends.append(total_steps)
                success_count += 1
                pbar.update(1)
    finally:
        pbar.close()
        env.close()

    if success_count == 0:
        raise RuntimeError("Expert failed on all attempted episodes; aborting dataset save.")

    front_all = np.concatenate(front_list, axis=0)
    wrist_all = np.concatenate(wrist_list, axis=0)
    proprio_all = np.concatenate(proprio_list, axis=0)
    action_all = np.concatenate(action_list, axis=0)
    ep_ends = np.asarray(episode_ends, dtype=np.int64)

    proprio_mean = proprio_all.mean(axis=0)
    proprio_std = np.maximum(proprio_all.std(axis=0), 1e-4)
    action_mean = action_all.mean(axis=0)
    action_std = np.maximum(action_all.std(axis=0), 1e-4)

    with h5py.File(output_path, "w") as f:
        f.create_dataset("front_rgb", data=front_all, compression="lzf")
        f.create_dataset("wrist_rgb", data=wrist_all, compression="lzf")
        f.create_dataset("proprio", data=proprio_all)
        f.create_dataset("actions", data=action_all)
        f.create_dataset("episode_ends", data=ep_ends)
        f.create_dataset("proprio_mean", data=proprio_mean)
        f.create_dataset("proprio_std", data=proprio_std)
        f.create_dataset("action_mean", data=action_mean)
        f.create_dataset("action_std", data=action_std)
        f.attrs["num_episodes"] = success_count
        f.attrs["attempts"] = attempts
        f.attrs["image_size"] = image_size
        f.attrs["domain_randomization"] = domain_randomization

    return {
        "path": str(output_path),
        "num_episodes": success_count,
        "attempts": attempts,
        "expert_success_rate": success_count / max(1, attempts),
        "total_steps": total_steps,
        "mean_episode_len": total_steps / success_count,
    }


class VisuoDrawerDataset(Dataset):
    """In-RAM cached HDF5 visuomotor dataset (fast on workstations with large RAM)."""

    def __init__(
        self,
        h5_path: Path,
        obs_horizon: int = 1,
        pred_horizon: int = 16,
        split: str = "train",
        val_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        self.obs_horizon = obs_horizon
        self.pred_horizon = pred_horizon

        with h5py.File(h5_path, "r") as f:
            self.front_rgb = f["front_rgb"][:]
            self.wrist_rgb = f["wrist_rgb"][:]
            self.proprio = f["proprio"][:].astype(np.float32)
            self.actions = f["actions"][:].astype(np.float32)
            self.episode_ends = f["episode_ends"][:].astype(np.int64)
            self.proprio_mean = f["proprio_mean"][:].astype(np.float32)
            self.proprio_std = f["proprio_std"][:].astype(np.float32)
            self.action_mean = f["action_mean"][:].astype(np.float32)
            self.action_std = f["action_std"][:].astype(np.float32)

        # Normalize proprio & actions
        self.proprio_norm = (self.proprio - self.proprio_mean) / self.proprio_std
        self.actions_norm = (self.actions - self.action_mean) / self.action_std

        num_eps = len(self.episode_ends)
        n_val = max(1, int(round(num_eps * val_ratio))) if num_eps >= 5 else 0
        val_start_ep = num_eps - n_val

        ep_starts = np.concatenate([[0], self.episode_ends[:-1]])
        self.indices: list[tuple[int, int, int]] = []  # (ep_start, ep_end, t)
        for ep_idx in range(num_eps):
            is_val = ep_idx >= val_start_ep
            if (split == "train" and is_val) or (split == "val" and not is_val):
                continue
            s, e = int(ep_starts[ep_idx]), int(self.episode_ends[ep_idx])
            for t in range(s, e):
                self.indices.append((s, e, t))

    def get_norm_stats(self) -> dict[str, np.ndarray]:
        return {
            "proprio_mean": self.proprio_mean,
            "proprio_std": self.proprio_std,
            "action_mean": self.action_mean,
            "action_std": self.action_std,
        }

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s, e, t = self.indices[idx]

        # Gather obs_horizon frames (pad by repeating episode start if t < s + obs_horizon - 1)
        obs_idxs = [max(s, t - self.obs_horizon + 1 + i) for i in range(self.obs_horizon)]
        front = self.front_rgb[obs_idxs]  # (To, H, W, 3) uint8
        wrist = self.wrist_rgb[obs_idxs]
        proprio = self.proprio_norm[obs_idxs]  # (To, D)

        # Gather pred_horizon future actions (pad by repeating last action if past episode end)
        act_idxs = [min(e - 1, t + i) for i in range(self.pred_horizon)]
        actions = self.actions_norm[act_idxs]  # (K, A)

        front_t = torch.from_numpy(front)  # uint8 (To, H, W, 3) -> convert on GPU for 4x less PCIe & zero CPU float overhead
        wrist_t = torch.from_numpy(wrist)
        proprio_t = torch.from_numpy(proprio)
        actions_t = torch.from_numpy(actions)

        if self.obs_horizon == 1:
            front_t = front_t.squeeze(0)
            wrist_t = wrist_t.squeeze(0)
            proprio_t = proprio_t.squeeze(0)

        return {
            "front_rgb": front_t,
            "wrist_rgb": wrist_t,
            "proprio": proprio_t,
            "actions": actions_t,
        }
