"""Interactive Gradio Web Console for Natural-Language UR5e Drawer Manipulation (CLIP-VLA / Lang-ACT / Expert)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
import tempfile
from typing import Any

import gradio as gr
import imageio.v2 as imageio
import numpy as np
import torch

from .env_lang import OBJECT_NAMES, LangEnvConfig, UR5LangDrawerEnv, tokenize_instruction
from .expert_lang import LangDrawerScriptedExpert
from .models.clip_vla import CLIPTextEmbedder, CLIPVLAConfig, CLIPVLAPolicy
from .models.lang_act import LangACTConfig, LangACTPolicy


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

_MODEL_CACHE: dict[str, Any] = {}
_CLIP_EMBEDDERS: dict[str, CLIPTextEmbedder] = {}


def _get_clip_embedder(cfg: CLIPVLAConfig) -> CLIPTextEmbedder:
    key = f"{cfg.clip_model_name}:{cfg.center_text}:{cfg.prototype_grounding}:{cfg.prototype_temp}"
    if key not in _CLIP_EMBEDDERS:
        _CLIP_EMBEDDERS[key] = CLIPTextEmbedder(
            model_name=cfg.clip_model_name,
            device=DEVICE,
            center_text=cfg.center_text,
            prototype_grounding=cfg.prototype_grounding,
            prototype_temp=cfg.prototype_temp,
        )
    return _CLIP_EMBEDDERS[key]


def _load_selected_model(choice: str) -> tuple[str, Any, dict[str, np.ndarray]]:
    if choice in _MODEL_CACHE:
        return _MODEL_CACHE[choice]

    if choice.startswith("Pretrained CLIP-VLA"):
        v4_ckpt = PROJECT_ROOT / "runs" / "stage3_clip_vla_v4" / "checkpoints" / "best_ema.pt"
        ckpt = v4_ckpt if v4_ckpt.exists() else (PROJECT_ROOT / "runs" / "stage3_clip_vla" / "checkpoints" / "best_ema.pt")
        if not ckpt.exists():
            raise FileNotFoundError(f"CLIP-VLA checkpoint not ready yet: {ckpt}")
        payload = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model = CLIPVLAPolicy(CLIPVLAConfig(**payload["cfg"])).to(DEVICE)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        ns = {k: np.asarray(v, dtype=np.float32) for k, v in payload["norm_stats"].items()}
        res = ("clip_vla", model, ns)
    elif choice.startswith("FiLM Lang-ACT"):
        sub = "stage2_lang_act_s1" if "seed 1" in choice else "stage2_lang_act"
        ckpt = PROJECT_ROOT / "runs" / sub / "checkpoints" / "best_ema.pt"
        payload = torch.load(ckpt, map_location=DEVICE, weights_only=False)
        model = LangACTPolicy(LangACTConfig(**payload["cfg"])).to(DEVICE)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        ns = {k: np.asarray(v, dtype=np.float32) for k, v in payload["norm_stats"].items()}
        res = ("lang_act", model, ns)
    else:
        res = ("expert", None, {})

    _MODEL_CACHE[choice] = res
    return res


def _infer_target_for_scoring(instruction: str) -> str:
    txt = instruction.lower()
    if any(w in txt for w in ("blue", "sapphire", "azure", "cobalt", "navy")):
        return "blue_cube"
    if any(w in txt for w in ("green", "emerald", "jade", "forest", "lime", "cyl", "pillar", "tube")):
        return "green_cyl"
    return "red_cube"


def preview_scene(seed: int, condition: str) -> np.ndarray:
    dr = condition == "DR (Phys + Vis)"
    jitter = 0.03 if condition == "CamJitter ±3cm" else 0.0
    env = UR5LangDrawerEnv(LangEnvConfig(render_cameras=False, domain_randomization=dr, cam_jitter_m=jitter))
    try:
        env.reset(seed=int(seed))
        return env.render_video_frame()
    finally:
        env.close()


def _format_status(info: dict[str, Any], instruction: str, model_choice: str, target_for_score: str, running: bool) -> str:
    header = (
        f"### ⏳ 实时执行中（第 {info['step']} 步 · 模型：`{model_choice}`）"
        if running
        else f"### ✅ 执行结束（共 {info['step']} 步 · 模型：`{model_choice}`）"
    )
    return (
        f"{header}\n"
        f"- **输入指令**：`{instruction}`\n"
        f"- **1. 拉开抽屉**：{'✅ 已拉开' if info['opened'] else '⏳ 进行中...'}\n"
        f"- **2. 抓取目标 (`{target_for_score}`)**：{'✅ 已抓起' if info['grasped_target'] else '⏳ 等待中...'}\n"
        f"- **3. 误触其他干扰物**：{'⚠️ 有误触' if info['wrong_object_grasp'] else '✅ 零误触'}\n"
        f"- **4. 放入抽屉并关合**：{'🎉 全流程成功！' if info['success'] else ('⏳ 进行中...' if running else '❌ 未完成')}\n"
    )


def run_language_command(instruction: str, model_choice: str, seed: int, condition: str):
    """Streaming generator: yields live dual-camera frames every 4 steps, then delivers full MP4 replay at the end."""
    dr = condition == "DR (Phys + Vis)"
    jitter = 0.03 if condition == "CamJitter ±3cm" else 0.0
    target_for_score = _infer_target_for_scoring(instruction)

    env = UR5LangDrawerEnv(LangEnvConfig(render_cameras=True, domain_randomization=dr, cam_jitter_m=jitter))
    expert = LangDrawerScriptedExpert()
    try:
        obs, info = env.reset(seed=int(seed), options={"target_name": target_for_score})
        expert.reset()
        init_frame = env.render_video_frame()
        yield init_frame, None, _format_status(info, instruction, model_choice, target_for_score, running=True)

        kind, model, ns = _load_selected_model(model_choice)
        clip_emb = None
        if kind == "clip_vla":
            embedder = _get_clip_embedder(model.cfg)
            if model.cfg.prototype_grounding:
                g = embedder.ground_instruction(instruction)
                if not g["accepted"]:
                    reject_md = (
                        f"### 🚫 已拒绝执行（陌生目标 OOD 拒识触发）\n"
                        f"- **指令**：`{instruction}`\n"
                        f"- **最高语义相似度**：`{g['max_similarity']:.3f}` < 阈值 `{g['threshold']:.2f}`\n"
                        f"- **原因**：未匹配到工作台已知物体锚点（红方块 / 蓝方块 / 绿圆柱），系统主动拒执行以防止盲目误抓。"
                    )
                    yield init_frame, None, reject_md
                    return
                clip_emb = g["probs"].unsqueeze(0).to(DEVICE)
            else:
                clip_emb = embedder.encode(instruction).unsqueeze(0).to(DEVICE)
        tok_ids = tokenize_instruction(instruction)

        action_q: deque[np.ndarray] = deque()
        frames = [init_frame]
        done = False
        while not done:
            if kind == "expert":
                act = expert.act(info)
            else:
                if len(action_q) == 0:
                    front = torch.from_numpy(obs["front_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
                    wrist = torch.from_numpy(obs["wrist_rgb"]).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
                    proprio = torch.from_numpy((obs["proprio"] - ns["proprio_mean"]) / ns["proprio_std"]).float().unsqueeze(0).to(DEVICE)
                    if kind == "clip_vla":
                        pred = model.predict_chunk(front, wrist, proprio, clip_emb)[0].cpu().numpy()
                    else:
                        tok = torch.from_numpy(tok_ids).long().unsqueeze(0).to(DEVICE)
                        pred = model.predict_chunk(front, wrist, proprio, tok)[0].cpu().numpy()
                    acts = np.clip(pred * ns["action_std"] + ns["action_mean"], -1.0, 1.0).astype(np.float32)
                    for a in acts[:4]:
                        action_q.append(a)
                act = action_q.popleft()

            obs, _, term, trunc, info = env.step(act)
            frame = env.render_video_frame()
            frames.append(frame)
            done = term or trunc

            # Stream live dual-camera frame & phase status to browser every 4 simulation steps
            if info["step"] % 4 == 0 and not done:
                yield frame, None, _format_status(info, instruction, model_choice, target_for_score, running=True)

        out_mp4 = Path(tempfile.gettempdir()) / f"ur5_vla_demo_s{int(seed)}.mp4"
        imageio.mimsave(out_mp4, frames, fps=20)
        yield frames[-1], str(out_mp4), _format_status(info, instruction, model_choice, target_for_score, running=False)
    finally:
        env.close()


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="UR5-VisuoDrawer · 自然语言具身智能交互控制台", fill_width=True) as demo:
        gr.Markdown(
            "# 🤖 UR5-VisuoDrawer · 自然语言具身智能交互控制台\n"
            "输入任意英文自然语言指令，实时驱动 MuJoCo 中的 **UR5e 机械臂**（纯双视角 RGB + 14 维本体状态，零物体真值坐标，纯物理接触）完成 **开抽屉 → 选物体抓取 → 放入 → 关抽屉**。"
        )
        with gr.Row(equal_height=False):
            with gr.Column(scale=2, min_width=340):
                instruction = gr.Textbox(
                    label="自然语言指令 (Natural Language Instruction)",
                    value="open the drawer and put the red cube inside",
                    placeholder="试试开放词表指令，例如: store the emerald pillar inside the drawer",
                    lines=2,
                )
                with gr.Row():
                    b_red = gr.Button("🔴 放红方块", size="sm")
                    b_blue = gr.Button("🔵 放蓝方块", size="sm")
                    b_green = gr.Button("🟢 放绿圆柱", size="sm")
                with gr.Row():
                    b_ov1 = gr.Button("✨ crimson box", size="sm")
                    b_ov2 = gr.Button("✨ sapphire box", size="sm")
                    b_ov3 = gr.Button("✨ emerald pillar", size="sm")

                model_choice = gr.Dropdown(
                    choices=[
                        "Pretrained CLIP-VLA v4 (Open-Vocab 83.3%)",
                        "FiLM Lang-ACT (seed 0)",
                        "FiLM Lang-ACT (seed 1)",
                        "Scripted Physical Expert",
                    ],
                    value="Pretrained CLIP-VLA v4 (Open-Vocab 83.3%)",
                    label="选择策略模型",
                )
                with gr.Row():
                    seed = gr.Number(value=60005, precision=0, label="随机场景种子")
                    condition = gr.Radio(
                        choices=["Nominal", "DR (Phys + Vis)", "CamJitter ±3cm"],
                        value="Nominal",
                        label="环境条件",
                    )
                with gr.Row():
                    btn_preview = gr.Button("🔄 预览随机桌面")
                    btn_run = gr.Button("▶️ 执行语言指令", variant="primary")
                status_out = gr.Markdown("点击 **预览随机桌面** 或 **执行语言指令** 开始演示。")

            with gr.Column(scale=5, min_width=640):
                img_out = gr.Image(
                    label="📺 双视角实时画面（左：第三视角 | 右：腕部第一视角）",
                    type="numpy",
                    height=420,
                )
                vid_out = gr.Video(
                    label="🎬 物理闭环完整回放 (20 fps MP4)",
                    height=380,
                )

        b_red.click(lambda: "open the drawer and put the red cube inside", outputs=instruction)
        b_blue.click(lambda: "place the blue block into the drawer and close it", outputs=instruction)
        b_green.click(lambda: "store the green cylinder in the drawer", outputs=instruction)
        b_ov1.click(lambda: "store the crimson square box inside the sliding drawer", outputs=instruction)
        b_ov2.click(lambda: "place the sapphire azure box into the drawer", outputs=instruction)
        b_ov3.click(lambda: "put the emerald jade pillar into the sliding drawer", outputs=instruction)

        btn_preview.click(preview_scene, inputs=[seed, condition], outputs=img_out)
        btn_run.click(run_language_command, inputs=[instruction, model_choice, seed, condition], outputs=[img_out, vid_out, status_out])
        demo.load(preview_scene, inputs=[seed, condition], outputs=img_out)
    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
