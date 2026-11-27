"""Command-line interface for UR5-VisuoDrawer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import collect_demonstrations
from .eval import evaluate_policy
from .scene_builder import build_scene_xml
from .train import train_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="UR5-VisuoDrawer CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("build-scene", help="Regenerate assets/ur5e_drawer_scene.xml")

    p_exp = sub.add_parser("eval-expert", help="Verify scripted expert & record videos")
    p_exp.add_argument("--episodes", type=int, default=20)
    p_exp.add_argument("--dr", action="store_true")
    p_exp.add_argument("--out", type=Path, default=Path("runs/expert_check"))
    p_exp.add_argument("--videos", type=int, default=3)

    p_col = sub.add_parser("collect", help="Collect HDF5 visual demonstrations")
    p_col.add_argument("--out", type=Path, default=Path("data/demos_dr80.h5"))
    p_col.add_argument("--episodes", type=int, default=80)
    p_col.add_argument("--seed-start", type=int, default=10000)
    p_col.add_argument("--no-dr", action="store_true")
    p_col.add_argument("--image-size", type=int, default=128)

    p_tr = sub.add_parser("train", help="Train ACT or Diffusion Policy")
    p_tr.add_argument("--method", choices=["act", "diffusion"], required=True)
    p_tr.add_argument("--data", type=Path, default=Path("data/demos_dr80.h5"))
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--epochs", type=int, default=80)
    p_tr.add_argument("--batch-size", type=int, default=32)
    p_tr.add_argument("--lr", type=float, default=1e-4)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--device", type=str, default="cuda:0")
    p_tr.add_argument("--chunk-size", type=int, default=16)
    p_tr.add_argument("--camera-mode", choices=["dual", "front_only"], default="dual")

    p_ev = sub.add_parser("eval", help="Evaluate trained policy checkpoint")
    p_ev.add_argument("--ckpt", type=Path, required=True)
    p_ev.add_argument("--out", type=Path, required=True)
    p_ev.add_argument("--episodes", type=int, default=20)
    p_ev.add_argument("--seed-start", type=int, default=50000)
    p_ev.add_argument("--dr", action="store_true")
    p_ev.add_argument("--cam-jitter", type=float, default=0.0)
    p_ev.add_argument("--device", type=str, default="cuda:0")
    p_ev.add_argument("--action-horizon", type=int, default=4)
    p_ev.add_argument("--videos", type=int, default=3)

    args = parser.parse_args()
    if args.cmd == "build-scene":
        p = build_scene_xml()
        print(f"Scene generated: {p}")
    elif args.cmd == "eval-expert":
        res = evaluate_policy(
            ckpt_path=None,
            out_dir=args.out,
            num_episodes=args.episodes,
            domain_randomization=args.dr,
            save_videos=args.videos,
            use_expert=True,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=2))
    elif args.cmd == "collect":
        res = collect_demonstrations(
            output_path=args.out,
            num_episodes=args.episodes,
            seed_start=args.seed_start,
            domain_randomization=not args.no_dr,
            image_size=args.image_size,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "train":
        res = train_policy(
            method=args.method,
            dataset_path=args.data,
            out_dir=args.out,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            device_str=args.device,
            chunk_size=args.chunk_size,
            camera_mode=args.camera_mode,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "eval":
        res = evaluate_policy(
            ckpt_path=args.ckpt,
            out_dir=args.out,
            num_episodes=args.episodes,
            seed_start=args.seed_start,
            domain_randomization=args.dr,
            cam_jitter_m=args.cam_jitter,
            device_str=args.device,
            action_horizon=args.action_horizon,
            save_videos=args.videos,
            use_expert=False,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "episodes"}, indent=2))


if __name__ == "__main__":
    main()
