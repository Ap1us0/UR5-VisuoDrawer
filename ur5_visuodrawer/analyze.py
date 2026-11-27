"""Generate Stage-1 benchmark comparison plots (ACT dual vs ACT front-only vs Diffusion Policy dual)."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def plot_stage1_comparison(runs_root: Path, out_png: Path) -> None:
    models = [
        ("ACT (Front-Only)", runs_root / "stage1_act_front"),
        ("ACT (Dual-Cam)", runs_root / "stage1_act_dual"),
        ("Diffusion (Dual-Cam)", runs_root / "stage1_dp_dual"),
    ]
    conditions = [
        ("Nominal", "eval_nominal", "eval_act_dr0.json", "eval_diffusion_dr0.json"),
        ("DR (Phys+Vis)", "eval_dr", "eval_act_dr1.json", "eval_diffusion_dr1.json"),
        ("Cam Jitter ±3cm", "eval_camjitter", "eval_act_dr0.json", "eval_diffusion_dr0.json"),
    ]

    data = np.zeros((len(models), len(conditions)))
    for i, (label, mdir) in enumerate(models):
        for j, (_, sub, f_act, f_dp) in enumerate(conditions):
            p = mdir / sub / (f_dp if "Diffusion" in label else f_act)
            if p.exists():
                obj = json.loads(p.read_text(encoding="utf-8"))
                data[i, j] = obj["success_rate"] * 100.0

    x = np.arange(len(conditions))
    width = 0.25
    colors = ["#7B8FA1", "#2B6CB0", "#DD6B20"]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=160)
    for i, (label, _) in enumerate(models):
        bars = ax.bar(x + (i - 1) * width, data[i], width, label=label, color=colors[i], edgecolor="#222", linewidth=0.6)
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}%", (b.get_x() + b.get_width() / 2, h + 1.5), ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_ylabel("Full 4-Stage Success Rate (%)", fontsize=11)
    ax.set_title("UR5-VisuoDrawer Stage 1: Single-Cam vs Dual-Cam & ACT vs Diffusion Policy", fontsize=12, fontweight="bold", pad=28)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in conditions], fontsize=10)
    ax.set_ylim(0, 114)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=3, fontsize=9.5)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    print(f"Saved comparison plot to: {out_png}")


if __name__ == "__main__":
    plot_stage1_comparison(Path("runs"), Path("runs/stage1_comparison.png"))
