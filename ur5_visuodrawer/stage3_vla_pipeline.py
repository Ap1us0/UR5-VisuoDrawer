"""Stage-3 Pretrained CLIP-VLA training & Open-Vocabulary Zero-Shot Language Evaluation vs FiLM Lang-ACT."""

from __future__ import annotations

import argparse
from collections import deque
import copy
import csv
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import h5py
import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from .env_lang import (
    INSTRUCTION_TEMPLATES,
    OBJECT_NAMES,
    VOCAB_LIST,
    LangEnvConfig,
    UR5LangDrawerEnv,
    tokenize_instruction,
)
from .models.clip_vla import CLIPTextEmbedder, CLIPVLAConfig, CLIPVLAPolicy
from .models.lang_act import LangACTConfig, LangACTPolicy


# Open-vocabulary zero-shot instructions using color & shape synonyms NEVER seen in training vocabulary!
OPEN_VOCAB_INSTRUCTIONS: dict[str, tuple[str, ...]] = {
    "red_cube": (
        "store the crimson square box inside the sliding drawer",
        "put the scarlet ruby block into the drawer",
    ),
    "blue_cube": (
        "place the sapphire azure box into the drawer",
        "tuck the cobalt navy square inside the drawer",
    ),
    "green_cyl": (
        "put the emerald jade pillar into the sliding drawer",
        "store the forest lime tube inside the drawer",
    ),
}


def _decode_tokens(tokens: np.ndarray) -> str:
    words = [VOCAB_LIST[int(i)] for i in tokens if 1 < int(i) < len(VOCAB_LIST)]
    return " ".join(words)


class CLIPVLADataset(Dataset):
    """Reuses Stage-2 HDF5 dataset and precomputes 512-D pretrained CLIP embeddings for every unique instruction."""

    def __init__(
        self,
        h5_path: Path,
        embedder: CLIPTextEmbedder,
        chunk_size: int = 16,
        split: str = "train",
        val_ratio: float = 0.1,
    ) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        with h5py.File(h5_path, "r") as f:
            self.front_rgb = f["front_rgb"][:]
            self.wrist_rgb = f["wrist_rgb"][:]
            self.proprio = f["proprio"][:].astype(np.float32)
            self.actions = f["actions"][:].astype(np.float32)
            text_tokens = f["text_tokens"][:].astype(np.int64)
            self.episode_ends = f["episode_ends"][:].astype(np.int64)
            self.proprio_mean = f["proprio_mean"][:].astype(np.float32)
            self.proprio_std = f["proprio_std"][:].astype(np.float32)
            self.action_mean = f["action_mean"][:].astype(np.float32)
            self.action_std = f["action_std"][:].astype(np.float32)

        self.proprio_norm = (self.proprio - self.proprio_mean) / self.proprio_std
        self.actions_norm = (self.actions - self.action_mean) / self.action_std

        # Precompute CLIP text representation per episode (512-D embedding or 3-D zero-shot prototype distribution)
        num_eps = len(self.episode_ends)
        ep_starts = np.concatenate([[0], self.episode_ends[:-1]])
        emb_dim = 3 if embedder.prototype_grounding else 512
        self.ep_clip_embs = np.zeros((num_eps, emb_dim), dtype=np.float32)
        for ep_idx in range(num_eps):
            s = int(ep_starts[ep_idx])
            sentence = _decode_tokens(text_tokens[s])
            self.ep_clip_embs[ep_idx] = embedder.encode(sentence).numpy()

        n_val = max(3, int(round(num_eps * val_ratio)))
        val_start = num_eps - n_val
        self.indices: list[tuple[int, int, int, int]] = []
        for ep_idx in range(num_eps):
            is_val = ep_idx >= val_start
            if (split == "train" and is_val) or (split == "val" and not is_val):
                continue
            s, e = int(ep_starts[ep_idx]), int(self.episode_ends[ep_idx])
            for t in range(s, e):
                self.indices.append((ep_idx, s, e, t))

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
        ep_idx, _, e, t = self.indices[idx]
        act_idxs = [min(e - 1, t + i) for i in range(self.chunk_size)]
        return {
            "front_rgb": torch.from_numpy(self.front_rgb[t]),
            "wrist_rgb": torch.from_numpy(self.wrist_rgb[t]),
            "proprio": torch.from_numpy(self.proprio_norm[t]),
            "clip_emb": torch.from_numpy(self.ep_clip_embs[ep_idx]),
            "actions": torch.from_numpy(self.actions_norm[act_idxs]),
        }


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


def train_clip_vla(
    dataset_path: Path,
    out_dir: Path,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 2e-4,
    seed: int = 0,
    device_str: str = "cuda:0",
    chunk_size: int = 16,
    center_text: bool = True,
    prototype_grounding: bool = False,
    use_cvae: bool = True,
    text_noise_std: float = 0.005,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    embedder = CLIPTextEmbedder(device=device, center_text=center_text, prototype_grounding=prototype_grounding)
    train_ds = CLIPVLADataset(dataset_path, embedder, chunk_size=chunk_size, split="train")
    val_ds = CLIPVLADataset(dataset_path, embedder, chunk_size=chunk_size, split="val")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=amp_enabled)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=amp_enabled)

    def _prep_img(x: torch.Tensor) -> torch.Tensor:
        return x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    cfg = CLIPVLAConfig(
        chunk_size=chunk_size,
        image_size=int(train_ds.front_rgb.shape[1]),
        center_text=center_text,
        prototype_grounding=prototype_grounding,
        use_cvae=use_cvae,
    )
    model = CLIPVLAPolicy(cfg).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_model.eval()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    norm_stats = train_ds.get_norm_stats()

    best_val = float("inf")
    last_train = last_val = float("inf")
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        for epoch in tqdm(range(1, epochs + 1), desc=f"Train CLIP-VLA ({device})"):
            model.train()
            t_losses = []
            for batch in train_loader:
                front = _prep_img(batch["front_rgb"])
                wrist = _prep_img(batch["wrist_rgb"])
                proprio = batch["proprio"].to(device, non_blocking=True)
                clip_emb = batch["clip_emb"].to(device, non_blocking=True)
                if text_noise_std > 0.0:
                    if prototype_grounding:
                        clip_emb = torch.clamp(clip_emb + text_noise_std * torch.randn_like(clip_emb), min=0.0)
                        clip_emb = clip_emb / clip_emb.sum(dim=-1, keepdim=True).clamp(min=1e-6)
                    else:
                        clip_emb = torch.nn.functional.normalize(clip_emb + text_noise_std * torch.randn_like(clip_emb), dim=-1)
                actions = batch["actions"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    loss = model(front, wrist, proprio, clip_emb, actions)["loss"]
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                _update_ema(ema_model, model, decay=0.995)
                t_losses.append(float(loss.item()))

            sched.step()
            last_train = float(np.mean(t_losses))

            ema_model.eval()
            v_losses = []
            with torch.no_grad():
                for batch in val_loader:
                    front = _prep_img(batch["front_rgb"])
                    wrist = _prep_img(batch["wrist_rgb"])
                    proprio = batch["proprio"].to(device, non_blocking=True)
                    clip_emb = batch["clip_emb"].to(device, non_blocking=True)
                    actions = batch["actions"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                        vloss = ema_model(front, wrist, proprio, clip_emb, actions)["loss"]
                    v_losses.append(float(vloss.item()))
            last_val = float(np.mean(v_losses))
            writer.writerow({"epoch": epoch, "train_loss": round(last_train, 6), "val_loss": round(last_val, 6), "lr": round(opt.param_groups[0]["lr"], 8)})
            f_csv.flush()

            if last_val < best_val:
                best_val = last_val
                torch.save(
                    {
                        "method": "clip_vla",
                        "cfg": asdict(cfg),
                        "state_dict": ema_model.state_dict(),
                        "norm_stats": {k: v.tolist() for k, v in norm_stats.items()},
                        "epoch": epoch,
                        "val_loss": best_val,
                    },
                    ckpt_dir / "best_ema.pt",
                )

    summary = {
        "method": "clip_vla",
        "center_text": center_text,
        "prototype_grounding": prototype_grounding,
        "text_noise_std": text_noise_std,
        "device": str(device),
        "epochs": epochs,
        "batch_size": batch_size,
        "seed": seed,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "best_val_loss": best_val,
        "final_train_loss": last_train,
        "final_val_loss": last_val,
        "best_checkpoint": str(ckpt_dir / "best_ema.pt"),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def eval_clip_vla(
    ckpt_path: Path,
    out_dir: Path,
    episodes_per_object: int = 10,
    seed_start: int = 60000,
    domain_randomization: bool = False,
    cam_jitter_m: float = 0.0,
    mode: str = "nominal",
    device_str: str = "cuda:0",
    action_horizon: int = 4,
    save_videos: int = 2,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    if save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = CLIPVLAConfig(**payload["cfg"])
    model = CLIPVLAPolicy(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    ns = {k: np.asarray(v, dtype=np.float32) for k, v in payload["norm_stats"].items()}
    embedder = CLIPTextEmbedder(
        cfg.clip_model_name,
        device=device,
        center_text=cfg.center_text,
        prototype_grounding=cfg.prototype_grounding,
        prototype_temp=cfg.prototype_temp,
    )

    env = UR5LangDrawerEnv(
        LangEnvConfig(
            image_size=cfg.image_size,
            render_cameras=True,
            domain_randomization=domain_randomization,
            dr_visual=domain_randomization,
            dr_physics=domain_randomization,
            cam_jitter_m=cam_jitter_m,
            heldout_paraphrase=(mode == "paraphrase"),
        )
    )

    results = []
    total_eps = episodes_per_object * len(OBJECT_NAMES)
    try:
        for i in tqdm(range(total_eps), desc=f"Eval CLIP-VLA [{mode}]"):
            target_name = OBJECT_NAMES[i % len(OBJECT_NAMES)]
            ep_seed = seed_start + i
            obs, info = env.reset(seed=ep_seed, options={"target_name": target_name})

            if mode == "open_vocab":
                pool = OPEN_VOCAB_INSTRUCTIONS[target_name]
                fed_text = pool[i % len(pool)]
            elif mode == "shuffled":
                wrong_obj = OBJECT_NAMES[(i + 1) % len(OBJECT_NAMES)]
                fed_text = INSTRUCTION_TEMPLATES[wrong_obj][0]
            else:
                fed_text = info["instruction"]

            clip_emb = embedder.encode(fed_text).unsqueeze(0).to(device)
            action_q: deque[np.ndarray] = deque()
            frames = []
            record = i < save_videos
            done = False
            while not done:
                if record:
                    frames.append(env.render_video_frame())
                if len(action_q) == 0:
                    front = torch.from_numpy(obs["front_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    wrist = torch.from_numpy(obs["wrist_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    proprio = torch.from_numpy((obs["proprio"] - ns["proprio_mean"]) / ns["proprio_std"]).float().unsqueeze(0).to(device)
                    pred = model.predict_chunk(front, wrist, proprio, clip_emb)[0].cpu().numpy()
                    acts = np.clip(pred * ns["action_std"] + ns["action_mean"], -1.0, 1.0).astype(np.float32)
                    for a in acts[:action_horizon]:
                        action_q.append(a)
                obs, _, term, trunc, info = env.step(action_q.popleft())
                done = term or trunc

            if record:
                frames.append(env.render_video_frame())
                st = "ok" if info["success"] else "fail"
                imageio.mimsave(video_dir / f"vla_{mode}_{target_name}_s{ep_seed}_{st}.mp4", frames, fps=20)

            results.append(
                {
                    "seed": ep_seed,
                    "target_name": target_name,
                    "fed_text": fed_text,
                    "steps": int(info["step"]),
                    "opened": bool(info["opened"]),
                    "grasped_target": bool(info["grasped_target"]),
                    "wrong_object_grasp": bool(info["wrong_object_grasp"]),
                    "placed_target": bool(info["placed_target"]),
                    "closed": bool(info["closed"]),
                    "success": bool(info["success"]),
                }
            )
    finally:
        env.close()

    n = max(1, len(results))
    by_obj = {
        name: sum(r["success"] for r in results if r["target_name"] == name) / max(1, sum(1 for r in results if r["target_name"] == name))
        for name in OBJECT_NAMES
    }
    summary = {
        "mode": mode,
        "num_episodes": len(results),
        "opened_rate": sum(r["opened"] for r in results) / n,
        "grasped_target_rate": sum(r["grasped_target"] for r in results) / n,
        "wrong_object_rate": sum(r["wrong_object_grasp"] for r in results) / n,
        "placed_target_rate": sum(r["placed_target"] for r in results) / n,
        "success_rate": sum(r["success"] for r in results) / n,
        "by_object_success": by_obj,
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "episodes": results,
    }
    (out_dir / f"eval_{mode}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def eval_lang_act_open_vocab(
    ckpt_path: Path,
    out_dir: Path,
    episodes_per_object: int = 10,
    seed_start: int = 60000,
    device_str: str = "cuda:0",
) -> dict[str, Any]:
    """Test closed-vocab FiLM Lang-ACT on OPEN_VOCAB_INSTRUCTIONS to quantify open-vocabulary advantage of CLIP-VLA."""
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LangACTConfig(**payload["cfg"])
    model = LangACTPolicy(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    ns = {k: np.asarray(v, dtype=np.float32) for k, v in payload["norm_stats"].items()}

    env = UR5LangDrawerEnv(LangEnvConfig(image_size=cfg.image_size, render_cameras=True))
    results = []
    total_eps = episodes_per_object * len(OBJECT_NAMES)
    try:
        for i in tqdm(range(total_eps), desc="Eval Lang-ACT [open_vocab]"):
            target_name = OBJECT_NAMES[i % len(OBJECT_NAMES)]
            obs, info = env.reset(seed=seed_start + i, options={"target_name": target_name})
            pool = OPEN_VOCAB_INSTRUCTIONS[target_name]
            fed_text = pool[i % len(pool)]
            fed_tok = tokenize_instruction(fed_text)

            action_q: deque[np.ndarray] = deque()
            done = False
            while not done:
                if len(action_q) == 0:
                    front = torch.from_numpy(obs["front_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    wrist = torch.from_numpy(obs["wrist_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    proprio = torch.from_numpy((obs["proprio"] - ns["proprio_mean"]) / ns["proprio_std"]).float().unsqueeze(0).to(device)
                    tok = torch.from_numpy(fed_tok).long().unsqueeze(0).to(device)
                    pred = model.predict_chunk(front, wrist, proprio, tok)[0].cpu().numpy()
                    acts = np.clip(pred * ns["action_std"] + ns["action_mean"], -1.0, 1.0).astype(np.float32)
                    for a in acts[:4]:
                        action_q.append(a)
                obs, _, term, trunc, info = env.step(action_q.popleft())
                done = term or trunc
            results.append({"success": bool(info["success"]), "wrong_object_grasp": bool(info["wrong_object_grasp"])})
    finally:
        env.close()

    n = max(1, len(results))
    summary = {
        "mode": "open_vocab",
        "num_episodes": len(results),
        "success_rate": sum(r["success"] for r in results) / n,
        "wrong_object_rate": sum(r["wrong_object_grasp"] for r in results) / n,
    }
    (out_dir / "eval_open_vocab.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def plot_vla_vs_lang_act(lang_act_dir: Path, vla_dir: Path, out_png: Path) -> None:
    modes = [
        ("Nominal\n(In-Vocab)", "nominal"),
        ("Held-out\nParaphrase", "paraphrase"),
        ("Open-Vocab\nZero-Shot!", "open_vocab"),
        ("DR\n(Phys+Vis)", "dr"),
        ("CamJitter\n±3cm", "camjitter"),
    ]
    la_vals, vla_vals = [], []
    for _, m in modes:
        p1 = lang_act_dir / f"eval_{m}" / f"eval_{m}.json"
        p2 = vla_dir / f"eval_{m}" / f"eval_{m}.json"
        la_vals.append(json.loads(p1.read_text(encoding="utf-8"))["success_rate"] * 100.0 if p1.exists() else 0.0)
        vla_vals.append(json.loads(p2.read_text(encoding="utf-8"))["success_rate"] * 100.0 if p2.exists() else 0.0)

    x = np.arange(len(modes))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.6, 4.9), dpi=160)
    b1 = ax.bar(x - w / 2, la_vals, w, label="FiLM Lang-ACT (Closed-Vocab)", color="#4A5568", edgecolor="#222", linewidth=0.6)
    b2 = ax.bar(x + w / 2, vla_vals, w, label="Pretrained CLIP-VLA (Open-Vocab)", color="#2B6CB0", edgecolor="#222", linewidth=0.6)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}%", (b.get_x() + b.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Target Full 4-Stage Success Rate (%)", fontsize=11)
    ax.set_title("UR5-VisuoDrawer Stage 3: Closed-Vocab Lang-ACT vs Pretrained Open-Vocab CLIP-VLA", fontsize=12, fontweight="bold", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in modes], fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=9.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved VLA comparison plot to: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-3 Pretrained CLIP-VLA CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data", type=Path, default=Path("data/demos_stage2_lang180.h5"))
    p_tr.add_argument("--out", type=Path, default=Path("runs/stage3_clip_vla"))
    p_tr.add_argument("--epochs", type=int, default=45)
    p_tr.add_argument("--batch-size", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=2e-4)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--device", type=str, default="cuda:0")
    p_tr.add_argument("--no-center-text", action="store_true")
    p_tr.add_argument("--prototype-grounding", action="store_true")
    p_tr.add_argument("--no-cvae", action="store_true")
    p_tr.add_argument("--text-noise-std", type=float, default=0.005)

    p_ev = sub.add_parser("eval-suite")
    p_ev.add_argument("--ckpt", type=Path, default=Path("runs/stage3_clip_vla/checkpoints/best_ema.pt"))
    p_ev.add_argument("--lang-act-ckpt", type=Path, default=Path("runs/stage2_lang_act/checkpoints/best_ema.pt"))
    p_ev.add_argument("--out", type=Path, default=Path("runs/stage3_clip_vla"))
    p_ev.add_argument("--per-obj", type=int, default=10)
    p_ev.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()
    if args.cmd == "train":
        res = train_clip_vla(
            args.data,
            args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device_str=args.device,
            center_text=not args.no_center_text,
            prototype_grounding=args.prototype_grounding,
            use_cvae=not args.no_cvae,
            text_noise_std=args.text_noise_std,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "eval-suite":
        suites = [
            ("nominal", dict(domain_randomization=False, cam_jitter_m=0.0, save_videos=3)),
            ("paraphrase", dict(domain_randomization=False, cam_jitter_m=0.0, save_videos=2)),
            ("open_vocab", dict(domain_randomization=False, cam_jitter_m=0.0, save_videos=3)),
            ("dr", dict(domain_randomization=True, cam_jitter_m=0.0, save_videos=2)),
            ("camjitter", dict(domain_randomization=False, cam_jitter_m=0.03, save_videos=2)),
            ("shuffled", dict(domain_randomization=False, cam_jitter_m=0.0, save_videos=1)),
        ]
        all_res = {}
        for mode, kw in suites:
            r = eval_clip_vla(args.ckpt, args.out / f"eval_{mode}", episodes_per_object=args.per_obj, mode=mode, device_str=args.device, **kw)
            all_res[mode] = {k: v for k, v in r.items() if k != "episodes"}
            print(f"[CLIP-VLA {mode}]", json.dumps(all_res[mode], indent=2))
        (args.out / "suite_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")

        # Also benchmark closed-vocab Lang-ACT on open_vocab for fair comparison
        if args.lang_act_ckpt.exists():
            la_ov = eval_lang_act_open_vocab(
                args.lang_act_ckpt,
                args.lang_act_ckpt.parent.parent / "eval_open_vocab",
                episodes_per_object=args.per_obj,
                device_str=args.device,
            )
            print("[Lang-ACT open_vocab]", json.dumps(la_ov, indent=2))
            plot_vla_vs_lang_act(args.lang_act_ckpt.parent.parent, args.out, args.out / "vla_vs_lang_act.png")


if __name__ == "__main__":
    main()
