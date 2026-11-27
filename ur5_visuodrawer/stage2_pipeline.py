"""Stage-2 end-to-end pipeline: balanced multi-object demo collection, Lang-ACT training, OOD eval, and plotting."""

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
    MAX_TEXT_LEN,
    OBJECT_NAMES,
    VOCAB_LIST,
    LangEnvConfig,
    UR5LangDrawerEnv,
    tokenize_instruction,
)
from .expert_lang import LangDrawerScriptedExpert
from .models.lang_act import LangACTConfig, LangACTPolicy


def collect_lang_demos(
    output_path: Path,
    episodes_per_object: int = 60,
    seed_start: int = 30000,
    domain_randomization: bool = True,
    image_size: int = 128,
) -> dict[str, Any]:
    """Collect balanced multi-object demonstrations (equal episodes per object, random slot permutations)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cfg = LangEnvConfig(
        image_size=image_size,
        render_cameras=True,
        domain_randomization=domain_randomization,
        dr_visual=domain_randomization,
        dr_physics=domain_randomization,
        heldout_paraphrase=False,
    )
    env = UR5LangDrawerEnv(cfg)
    expert = LangDrawerScriptedExpert(max_delta_xyz=cfg.max_delta_xyz)

    target_total = episodes_per_object * len(OBJECT_NAMES)
    counts = {n: 0 for n in OBJECT_NAMES}
    front_list, wrist_list, proprio_list, action_list, text_list = [], [], [], [], []
    episode_ends: list[int] = []
    attempts = 0
    total_steps = 0

    pbar = tqdm(total=target_total, desc="Collecting Stage-2 multi-object demos")
    try:
        while sum(counts.values()) < target_total and attempts < target_total * 2:
            # Round-robin across objects that still need episodes
            remaining = [n for n in OBJECT_NAMES if counts[n] < episodes_per_object]
            target_name = remaining[attempts % len(remaining)]
            ep_seed = seed_start + attempts
            attempts += 1

            obs, info = env.reset(seed=ep_seed, options={"target_name": target_name})
            expert.reset()

            ep_f, ep_w, ep_p, ep_a, ep_t = [], [], [], [], []
            done = False
            while not done:
                act = expert.act(info)
                ep_f.append(obs["front_rgb"])
                ep_w.append(obs["wrist_rgb"])
                ep_p.append(obs["proprio"])
                ep_a.append(act)
                ep_t.append(obs["text_tokens"])

                obs, _, term, trunc, info = env.step(act)
                done = term or trunc

            if info.get("success", False) and not info.get("wrong_object_grasp", False):
                front_list.append(np.asarray(ep_f, dtype=np.uint8))
                wrist_list.append(np.asarray(ep_w, dtype=np.uint8))
                proprio_list.append(np.asarray(ep_p, dtype=np.float32))
                action_list.append(np.asarray(ep_a, dtype=np.float32))
                text_list.append(np.asarray(ep_t, dtype=np.int64))
                total_steps += len(ep_a)
                episode_ends.append(total_steps)
                counts[target_name] += 1
                pbar.update(1)
    finally:
        pbar.close()
        env.close()

    front_all = np.concatenate(front_list, axis=0)
    wrist_all = np.concatenate(wrist_list, axis=0)
    proprio_all = np.concatenate(proprio_list, axis=0)
    action_all = np.concatenate(action_list, axis=0)
    text_all = np.concatenate(text_list, axis=0)
    ep_ends = np.asarray(episode_ends, dtype=np.int64)

    p_mean, p_std = proprio_all.mean(axis=0), np.maximum(proprio_all.std(axis=0), 1e-4)
    a_mean, a_std = action_all.mean(axis=0), np.maximum(action_all.std(axis=0), 1e-4)

    with h5py.File(output_path, "w") as f:
        f.create_dataset("front_rgb", data=front_all, compression="lzf")
        f.create_dataset("wrist_rgb", data=wrist_all, compression="lzf")
        f.create_dataset("proprio", data=proprio_all)
        f.create_dataset("actions", data=action_all)
        f.create_dataset("text_tokens", data=text_all)
        f.create_dataset("episode_ends", data=ep_ends)
        f.create_dataset("proprio_mean", data=p_mean)
        f.create_dataset("proprio_std", data=p_std)
        f.create_dataset("action_mean", data=a_mean)
        f.create_dataset("action_std", data=a_std)

    summary = {
        "path": str(output_path),
        "counts": counts,
        "num_episodes": sum(counts.values()),
        "attempts": attempts,
        "expert_success_rate": sum(counts.values()) / max(1, attempts),
        "total_steps": total_steps,
        "mean_episode_len": total_steps / max(1, sum(counts.values())),
    }
    return summary


class LangVisuoDataset(Dataset):
    def __init__(self, h5_path: Path, chunk_size: int = 16, split: str = "train", val_ratio: float = 0.1) -> None:
        super().__init__()
        self.chunk_size = chunk_size
        with h5py.File(h5_path, "r") as f:
            self.front_rgb = f["front_rgb"][:]
            self.wrist_rgb = f["wrist_rgb"][:]
            self.proprio = f["proprio"][:].astype(np.float32)
            self.actions = f["actions"][:].astype(np.float32)
            self.text_tokens = f["text_tokens"][:].astype(np.int64)
            self.episode_ends = f["episode_ends"][:].astype(np.int64)
            self.proprio_mean = f["proprio_mean"][:].astype(np.float32)
            self.proprio_std = f["proprio_std"][:].astype(np.float32)
            self.action_mean = f["action_mean"][:].astype(np.float32)
            self.action_std = f["action_std"][:].astype(np.float32)

        self.proprio_norm = (self.proprio - self.proprio_mean) / self.proprio_std
        self.actions_norm = (self.actions - self.action_mean) / self.action_std

        num_eps = len(self.episode_ends)
        n_val = max(3, int(round(num_eps * val_ratio)))
        val_start = num_eps - n_val
        ep_starts = np.concatenate([[0], self.episode_ends[:-1]])

        self.indices: list[tuple[int, int, int]] = []
        for ep_idx in range(num_eps):
            is_val = ep_idx >= val_start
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
        _, e, t = self.indices[idx]
        act_idxs = [min(e - 1, t + i) for i in range(self.chunk_size)]
        return {
            "front_rgb": torch.from_numpy(self.front_rgb[t]),
            "wrist_rgb": torch.from_numpy(self.wrist_rgb[t]),
            "proprio": torch.from_numpy(self.proprio_norm[t]),
            "text_tokens": torch.from_numpy(self.text_tokens[t]),
            "actions": torch.from_numpy(self.actions_norm[act_idxs]),
        }


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(b)


def train_lang_act(
    dataset_path: Path,
    out_dir: Path,
    epochs: int = 50,
    batch_size: int = 64,
    lr: float = 2e-4,
    seed: int = 0,
    device_str: str = "cuda:0",
    chunk_size: int = 16,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    def _prep_img(x: torch.Tensor) -> torch.Tensor:
        return x.to(device, non_blocking=True).permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)

    train_ds = LangVisuoDataset(dataset_path, chunk_size=chunk_size, split="train")
    val_ds = LangVisuoDataset(dataset_path, chunk_size=chunk_size, split="val")
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=amp_enabled)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=amp_enabled)

    cfg = LangACTConfig(
        chunk_size=chunk_size,
        image_size=int(train_ds.front_rgb.shape[1]),
        vocab_size=len(VOCAB_LIST) + 2,
        max_text_len=MAX_TEXT_LEN,
    )
    model = LangACTPolicy(cfg).to(device)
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
    last_val = float("inf")
    last_train = float("inf")
    with open(out_dir / "metrics.csv", "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        for epoch in tqdm(range(1, epochs + 1), desc=f"Train Lang-ACT ({device})"):
            model.train()
            t_losses = []
            for batch in train_loader:
                front = _prep_img(batch["front_rgb"])
                wrist = _prep_img(batch["wrist_rgb"])
                proprio = batch["proprio"].to(device, non_blocking=True)
                tokens = batch["text_tokens"].to(device, non_blocking=True)
                actions = batch["actions"].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                    loss = model(front, wrist, proprio, tokens, actions)["loss"]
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
                    tokens = batch["text_tokens"].to(device, non_blocking=True)
                    actions = batch["actions"].to(device, non_blocking=True)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
                        vloss = ema_model(front, wrist, proprio, tokens, actions)["loss"]
                    v_losses.append(float(vloss.item()))
            last_val = float(np.mean(v_losses))
            writer.writerow({"epoch": epoch, "train_loss": round(last_train, 6), "val_loss": round(last_val, 6), "lr": round(opt.param_groups[0]["lr"], 8)})
            f_csv.flush()

            if last_val < best_val:
                best_val = last_val
                torch.save(
                    {
                        "cfg": asdict(cfg),
                        "state_dict": ema_model.state_dict(),
                        "norm_stats": {k: v.tolist() for k, v in norm_stats.items()},
                        "epoch": epoch,
                        "val_loss": best_val,
                    },
                    ckpt_dir / "best_ema.pt",
                )

    summary = {
        "method": "lang_act",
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


def eval_lang_act(
    ckpt_path: Path,
    out_dir: Path,
    episodes_per_object: int = 10,
    seed_start: int = 60000,
    domain_randomization: bool = False,
    cam_jitter_m: float = 0.0,
    heldout_paraphrase: bool = False,
    shuffle_language: bool = False,
    device_str: str = "cuda:0",
    action_horizon: int = 4,
    save_videos: int = 3,
    tag: str = "nominal",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    if save_videos > 0:
        video_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LangACTConfig(**payload["cfg"])
    model = LangACTPolicy(cfg).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    ns = {k: np.asarray(v, dtype=np.float32) for k, v in payload["norm_stats"].items()}

    env = UR5LangDrawerEnv(
        LangEnvConfig(
            image_size=cfg.image_size,
            render_cameras=True,
            domain_randomization=domain_randomization,
            dr_visual=domain_randomization,
            dr_physics=domain_randomization,
            cam_jitter_m=cam_jitter_m,
            heldout_paraphrase=heldout_paraphrase,
        )
    )

    results: list[dict[str, Any]] = []
    total_eps = episodes_per_object * len(OBJECT_NAMES)
    try:
        for i in tqdm(range(total_eps), desc=f"Eval Lang-ACT [{tag}]"):
            target_name = OBJECT_NAMES[i % len(OBJECT_NAMES)]
            ep_seed = seed_start + i
            obs, info = env.reset(seed=ep_seed, options={"target_name": target_name})

            # Counterfactual language shuffle test: feed instruction for a DIFFERENT object!
            if shuffle_language:
                wrong_obj = OBJECT_NAMES[(i + 1) % len(OBJECT_NAMES)]
                fed_tokens = tokenize_instruction(INSTRUCTION_TEMPLATES[wrong_obj][0])
            else:
                fed_tokens = obs["text_tokens"]

            action_q: deque[np.ndarray] = deque()
            frames: list[np.ndarray] = []
            record = i < save_videos
            done = False
            while not done:
                if record:
                    frames.append(env.render_video_frame())
                if len(action_q) == 0:
                    front = torch.from_numpy(obs["front_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    wrist = torch.from_numpy(obs["wrist_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
                    proprio = torch.from_numpy((obs["proprio"] - ns["proprio_mean"]) / ns["proprio_std"]).float().unsqueeze(0).to(device)
                    tok = torch.from_numpy(fed_tokens).long().unsqueeze(0).to(device)
                    pred = model.predict_chunk(front, wrist, proprio, tok)[0].cpu().numpy()
                    acts = np.clip(pred * ns["action_std"] + ns["action_mean"], -1.0, 1.0).astype(np.float32)
                    for a in acts[:action_horizon]:
                        action_q.append(a)
                obs, _, term, trunc, info = env.step(action_q.popleft())
                done = term or trunc

            if record:
                frames.append(env.render_video_frame())
                st_str = "ok" if info["success"] else "fail"
                imageio.mimsave(video_dir / f"{tag}_{target_name}_s{ep_seed}_{st_str}.mp4", frames, fps=20)

            results.append(
                {
                    "seed": ep_seed,
                    "target_name": target_name,
                    "instruction": info["instruction"],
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
    by_obj = {}
    for name in OBJECT_NAMES:
        sub = [r for r in results if r["target_name"] == name]
        by_obj[name] = sum(r["success"] for r in sub) / max(1, len(sub))

    summary = {
        "tag": tag,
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
    (out_dir / f"eval_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def plot_stage2_results(run_dir: Path, out_png: Path) -> None:
    tags = [
        ("Nominal\n(3 Objects)", "nominal"),
        ("Held-out\nParaphrase", "paraphrase"),
        ("DR\n(Phys+Vis)", "dr"),
        ("CamJitter\n±3cm", "camjitter"),
        ("Shuffled Lang\n(Sanity Check)", "shuffled"),
    ]
    succ, wrong = [], []
    for _, t in tags:
        p = run_dir / f"eval_{t}" / f"eval_{t}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            succ.append(d["success_rate"] * 100.0)
            wrong.append(d["wrong_object_rate"] * 100.0)
        else:
            succ.append(0.0)
            wrong.append(0.0)

    x = np.arange(len(tags))
    w = 0.34
    fig, ax = plt.subplots(figsize=(9.5, 4.9), dpi=160)
    b1 = ax.bar(x - w / 2, succ, w, label="Target Full Success (%)", color="#2B6CB0", edgecolor="#222", linewidth=0.6)
    b2 = ax.bar(x + w / 2, wrong, w, label="Wrong-Object Grasp Rate (%)", color="#E53E3E", edgecolor="#222", linewidth=0.6)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}%", (b.get_x() + b.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Rate (%)", fontsize=11)
    ax.set_title("UR5-VisuoDrawer Stage 2: Language-Conditioned Multi-Object ACT Benchmark", fontsize=12, fontweight="bold", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels([t[0] for t in tags], fontsize=9.5)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=9.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved Stage-2 plot to: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage-2 Multi-Object Language-Conditioned ACT CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect")
    p_col.add_argument("--out", type=Path, default=Path("data/demos_stage2_lang180.h5"))
    p_col.add_argument("--per-obj", type=int, default=60)
    p_col.add_argument("--seed-start", type=int, default=30000)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data", type=Path, default=Path("data/demos_stage2_lang180.h5"))
    p_tr.add_argument("--out", type=Path, default=Path("runs/stage2_lang_act"))
    p_tr.add_argument("--epochs", type=int, default=50)
    p_tr.add_argument("--batch-size", type=int, default=64)
    p_tr.add_argument("--lr", type=float, default=2e-4)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--device", type=str, default="cuda:0")

    p_ev = sub.add_parser("eval-suite")
    p_ev.add_argument("--ckpt", type=Path, default=Path("runs/stage2_lang_act/checkpoints/best_ema.pt"))
    p_ev.add_argument("--out", type=Path, default=Path("runs/stage2_lang_act"))
    p_ev.add_argument("--per-obj", type=int, default=10)
    p_ev.add_argument("--device", type=str, default="cuda:0")

    args = parser.parse_args()
    if args.cmd == "collect":
        res = collect_lang_demos(args.out, episodes_per_object=args.per_obj, seed_start=args.seed_start)
        print(json.dumps(res, indent=2))
    elif args.cmd == "train":
        res = train_lang_act(args.data, args.out, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed, device_str=args.device)
        print(json.dumps(res, indent=2))
    elif args.cmd == "eval-suite":
        suites = [
            ("nominal", dict(domain_randomization=False, cam_jitter_m=0.0, heldout_paraphrase=False, shuffle_language=False, save_videos=3)),
            ("paraphrase", dict(domain_randomization=False, cam_jitter_m=0.0, heldout_paraphrase=True, shuffle_language=False, save_videos=2)),
            ("dr", dict(domain_randomization=True, cam_jitter_m=0.0, heldout_paraphrase=False, shuffle_language=False, save_videos=3)),
            ("camjitter", dict(domain_randomization=False, cam_jitter_m=0.03, heldout_paraphrase=False, shuffle_language=False, save_videos=2)),
            ("shuffled", dict(domain_randomization=False, cam_jitter_m=0.0, heldout_paraphrase=False, shuffle_language=True, save_videos=1)),
        ]
        all_res = {}
        for tag, kw in suites:
            r = eval_lang_act(args.ckpt, args.out / f"eval_{tag}", episodes_per_object=args.per_obj, device_str=args.device, tag=tag, **kw)
            all_res[tag] = {k: v for k, v in r.items() if k != "episodes"}
            print(f"[{tag}]", json.dumps(all_res[tag], indent=2))
        (args.out / "suite_summary.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
        plot_stage2_results(args.out, args.out / "stage2_comparison.png")


if __name__ == "__main__":
    main()
