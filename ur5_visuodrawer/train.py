"""Unified FP16-safe GPU training script for native PyTorch ACT and Diffusion Policy (RTX 2080 Ti optimized)."""

from __future__ import annotations

import copy
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import VisuoDrawerDataset
from .models import ACTConfig, ACTPolicy, DiffusionConfig, DiffusionPolicy


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ema_p, p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for ema_b, b in zip(ema_model.buffers(), model.buffers()):
            ema_b.copy_(b)


def train_policy(
    method: str,
    dataset_path: Path,
    out_dir: Path,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-4,
    seed: int = 0,
    device_str: str = "cuda:0",
    ema_decay: float = 0.995,
    chunk_size: int = 16,
    use_amp: bool = True,
    camera_mode: str = "dual",
) -> dict[str, Any]:
    """Train either 'act' or 'diffusion' on an HDF5 visuomotor dataset."""
    assert method in ("act", "diffusion"), f"Unsupported method: {method}"
    assert camera_mode in ("dual", "front_only"), f"Unsupported camera_mode: {camera_mode}"
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(use_amp and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    def _prep_img(x: torch.Tensor) -> torch.Tensor:
        x = x.to(device, non_blocking=True)
        if x.ndim == 4:  # (B, H, W, 3)
            x = x.permute(0, 3, 1, 2)
        else:  # (B, To, H, W, 3)
            x = x.permute(0, 1, 4, 2, 3)
        return x.float().mul_(1.0 / 255.0)

    obs_horizon = 1 if method == "act" else 2
    train_ds = VisuoDrawerDataset(dataset_path, obs_horizon=obs_horizon, pred_horizon=chunk_size, split="train")
    val_ds = VisuoDrawerDataset(dataset_path, obs_horizon=obs_horizon, pred_horizon=chunk_size, split="val")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    image_size = int(train_ds.front_rgb.shape[1])
    if method == "act":
        cfg = ACTConfig(chunk_size=chunk_size, image_size=image_size)
        model: torch.nn.Module = ACTPolicy(cfg).to(device)
    else:
        cfg = DiffusionConfig(obs_horizon=obs_horizon, pred_horizon=chunk_size, image_size=image_size)
        model = DiffusionPolicy(cfg).to(device)

    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    norm_stats = train_ds.get_norm_stats()

    metrics_path = out_dir / "metrics.csv"
    best_val = float("inf")
    history: list[dict[str, float]] = []

    with open(metrics_path, "w", newline="", encoding="utf-8") as csv_f:
        writer = csv.DictWriter(csv_f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()

        for epoch in tqdm(range(1, epochs + 1), desc=f"Train {method} ({device})"):
            model.train()
            train_losses = []
            for batch in train_loader:
                front = _prep_img(batch["front_rgb"])
                wrist = torch.zeros_like(front) if camera_mode == "front_only" else _prep_img(batch["wrist_rgb"])
                proprio = batch["proprio"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    if method == "act":
                        loss = model(front, wrist, proprio, actions)["loss"]
                    else:
                        loss = model.compute_loss(front, wrist, proprio, actions)["loss"]

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                _update_ema(ema_model, model, decay=ema_decay)
                train_losses.append(float(loss.item()))

            scheduler.step()
            train_loss = float(np.mean(train_losses)) if train_losses else 0.0

            # Validation using EMA model
            ema_model.eval()
            val_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    front = _prep_img(batch["front_rgb"])
                    wrist = torch.zeros_like(front) if camera_mode == "front_only" else _prep_img(batch["wrist_rgb"])
                    proprio = batch["proprio"].to(device, non_blocking=True)
                    actions = batch["actions"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                        if method == "act":
                            vloss = ema_model(front, wrist, proprio, actions)["loss"]
                        else:
                            vloss = ema_model.compute_loss(front, wrist, proprio, actions)["loss"]
                    val_losses.append(float(vloss.item()))

            val_loss = float(np.mean(val_losses)) if val_losses else train_loss
            row = {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "lr": round(optimizer.param_groups[0]["lr"], 8),
            }
            history.append(row)
            writer.writerow(row)
            csv_f.flush()

            if val_loss < best_val:
                best_val = val_loss
                _save_checkpoint(ckpt_dir / "best_ema.pt", method, cfg, ema_model, norm_stats, epoch, val_loss, camera_mode)

    _save_checkpoint(ckpt_dir / "last_ema.pt", method, cfg, ema_model, norm_stats, epochs, history[-1]["val_loss"], camera_mode)

    summary = {
        "method": method,
        "camera_mode": camera_mode,
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_val_loss": best_val,
        "final_train_loss": history[-1]["train_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "best_checkpoint": str(ckpt_dir / "best_ema.pt"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _save_checkpoint(
    path: Path,
    method: str,
    cfg: ACTConfig | DiffusionConfig,
    model: torch.nn.Module,
    norm_stats: dict[str, np.ndarray],
    epoch: int,
    val_loss: float,
    camera_mode: str = "dual",
) -> None:
    payload = {
        "method": method,
        "camera_mode": camera_mode,
        "cfg": asdict(cfg),
        "state_dict": model.state_dict(),
        "norm_stats": {k: v.tolist() for k, v in norm_stats.items()},
        "epoch": epoch,
        "val_loss": val_loss,
    }
    torch.save(payload, path)
