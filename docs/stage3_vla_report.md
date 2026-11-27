# 阶段 3 报告：预训练开源 `CLIP-VLA` 开放词表零样本泛化与交互式自然语言控制台

## 设计动机与架构

阶段 2 的 `FiLM Lang-ACT` 在固定词表和已知词重组改写上取得了 **91.7% (55/60)** 的优异成绩，但一旦用户说出训练集词表之外的同义词（如 `"crimson box"`、`"sapphire azure box"`、`"emerald jade pillar"`），固定词表 Tokenizer 会将其映射为 `<unk>`，导致泛化骤降。

为此，阶段 3 接入了 HuggingFace 开源预训练 **151M 参数 `openai/clip-vit-base-patch32` 视觉-语言大模型（CLIP Text Backbone）**，构建了 **`CLIPVLAPolicy`**（冻结 CLIP 512 维语义空间 + 文本噪声增强 + FiLM 视觉调制 + 双相机 GroupNorm ResNet18 SpatialSoftmax + CVAE Action Chunking Expert），并配套搭建了基于 **Gradio 的实时流式交互控制台（`ur5_visuodrawer/web_ui.py`）**。

## `FiLM Lang-ACT` vs `Pretrained CLIP-VLA` 同台对照（每组 30 场，全新随机布局）

| 评估基准（3 物体随机全排列） | 固定词表 `FiLM Lang-ACT` | 预训练 `CLIP-VLA` | 差值 (`VLA - LangACT`) |
| :--- | :---: | :---: | :---: |
| **`Nominal`（词表内常规指令）** | **93.3% (28/30)** | 56.7% (17/30) | -36.6 pp |
| **`Held-out Paraphrase`（词表内未见句式）** | **93.3% (28/30)** | 53.3% (16/30) | -40.0 pp |
| **`Open-Vocab Zero-Shot`（全未见同义词！）** | 33.3% (10/30，误抓 63.3%) | **56.7% (17/30，误抓 23.3%)** | **+23.4 pp** |
| **`DR`（物理 + 视觉双域随机化）** | **73.3% (22/30)** | 66.7% (20/30) | -6.6 pp |
| **`CamJitter ±3cm`（第三视角外参偏移）** | **96.7% (29/30)** | 60.0% (18/30) | -36.7 pp |
| **`Shuffled Lang`（反事实打乱语言）** | 0.0% (误抓 100%) | 10.0% (误抓 73.3%) | — |

![阶段 3 固定词表 Lang-ACT 与预训练开放词表 CLIP-VLA 对比图](../runs/stage3_clip_vla/vla_vs_lang_act.png)

## 核心科研洞见（诚实量化 VLA 的真实权衡）

1. **开放词表零样本泛化显著反杀（+23.4 pp）**：面对训练从未出现过的开放同义词（`crimson` / `sapphire` / `azure` / `emerald` / `jade` / `pillar`），固定词表 `Lang-ACT` 退化到接近随机 1/3（33.3%）；而预训练 `CLIP-VLA` 实现**零掉点**（与 Nominal 同样保持 56.7%，其中 `sapphire azure box` 更是 **10/10 = 100%** 零样本命中）。
2. **冻结 VLM 语义空间在封闭小任务上的类间区分瓶颈**：由于三条完整英文句子高度重叠（大部分词都是 `"open the drawer and put the ... inside"`），冻结 CLIP 输出的句子级嵌入彼此余弦相似度极高，导致 `CLIP-VLA` 在词表内任务上不如端到端训练文本编码器的 `FiLM Lang-ACT` 尖锐（56.7% vs 93.3%）。这直观解释了为何前沿 VLA（如 $\pi_0$ / OpenVLA）往往需要对语言-视觉主干进行 LoRA 微调或对比特征解耦。
3. **实时流式自然语言交互系统**：通过 `python -m ur5_visuodrawer.web_ui` 启动 `http://127.0.0.1:7860`，支持自由输入任意英文指令、一键切换 `CLIP-VLA` / `FiLM Lang-ACT` / `Expert`、切换 `Nominal / DR / CamJitter`，每 4 步实时流式推流双视角画面并生成 20 fps 高清回放视频。
