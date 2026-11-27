# UR5-VisuoDrawer

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-2.6%20CUDA-ee4c2c.svg)](https://pytorch.org/)
[![MuJoCo 4.0](https://img.shields.io/badge/MuJoCo-4.0-008080.svg)](https://mujoco.org/)
[![Tests](https://img.shields.io/badge/pytest-10%2F10%20passing-brightgreen.svg)](tests/)
[![Rollouts](https://img.shields.io/badge/Closed--Loop%20Eval-690%20Episodes-purple.svg)](docs/)

基于 **MuJoCo + PyTorch (CUDA)** 的 **UR5e 端到端双视角视觉长程抽屉操作与自然语言 VLA** 研究项目。全流程采用**纯真实物理接触与摩擦求解**（无任何物体绑定/吸附作弊）、**零上帝视角物体真值输入**，从零完整实现并系统对比了 **ACT、Diffusion Policy、FiLM Language-Conditioned ACT 与预训练开源 CLIP-VLA**，并配套了**实时流式自然语言 Web 交互控制台**。

[阶段 1：ACT vs Diffusion & 单/双视角消融报告](docs/stage1_report.md) · [阶段 2：多物体自然语言 `FiLM Lang-ACT` 双种子报告](docs/stage2_report.md) · [阶段 3：预训练 `CLIP-VLA` 开放词表零样本报告](docs/stage3_vla_report.md)

---

## 演示效果（工作室级高清双视角：左第三视角 | 右腕部第一视角）

所有演示均由冻结神经网络权重输出 4 维末端增量动作 `[dx, dy, dz, gripper]`，经 6-DoF 阻尼最小二乘 Jacobian IK 实时驱动官方 **UR5e** 完成 **开抽屉 → 抓取目标 → 放入抽屉 → 推合抽屉** 四阶段纯物理闭环：

| 阶段 1：双视角 ACT（物理+视觉 DR 90%） | 阶段 2：3 物体自然语言 `FiLM Lang-ACT`（91.7%） | 阶段 3：预训练 `CLIP-VLA`（开放词表 `"sapphire azure box"`） |
| :---: | :---: | :---: |
| ![Stage 1 ACT DR](docs/assets/demo_stage1_act_dr.gif)<br>[高清原速 MP4](runs/stage1_act_dual/eval_dr/videos/act_seed50000_ok.mp4) | ![Stage 2 Lang-ACT](docs/assets/demo_stage2_lang_act.gif)<br>[高清原速 MP4](runs/stage2_lang_act/eval_nominal/videos/nominal_green_cyl_s60002_ok.mp4) | ![Stage 3 CLIP-VLA Open-Vocab](docs/assets/demo_stage3_clip_vla_openvocab.gif)<br>[高清原速 MP4](runs/stage3_clip_vla/eval_open_vocab/videos/vla_open_vocab_blue_cube_s60001_ok.mp4) |

---

## 实时流式自然语言交互控制台（Gradio Web UI）

项目内置了面向演示与调试的交互式 Web 控制台（`python -m ur5_visuodrawer.web_ui`，访问 `http://127.0.0.1:7860`）：
* **自由自然语言输入 & 开放词表快捷测试**：支持输入任意英文指令（含训练未见同义词如 `"store the crimson square box inside the sliding drawer"`、`"put the emerald jade pillar into the sliding drawer"`）；
* **一键切换策略与环境扰动**：实时切换 `Pretrained CLIP-VLA (Open-Vocab)` / `FiLM Lang-ACT (seed 0 / 1)` / `Scripted Physical Expert`，自由组合 `Nominal` / `物理+视觉 DR` / `相机外参偏移 ±3cm` 与任意场景种子；
* **真·实时流式画面 + 4 阶段物理状态追踪**：每 4 步仿真流式推送最新双视角高清画面，实时亮起 `拉开抽屉 → 抓取目标 → 零误触 → 放入并关合` 状态，结束后自动生成 20 fps 高清 MP4 回放。

![UR5-VisuoDrawer 实时流式自然语言交互控制台](docs/assets/web_ui_preview.png)

---

## 系统架构与任务设计

```mermaid
flowchart LR
    A["双相机 RGB (128×128)<br/>front_cam + wrist_cam"] --> B["DualCameraEncoder<br/>GroupNorm ResNet18 + SpatialSoftmax"]
    C["自然语言指令<br/>(Text / Open-Vocab)"] --> D["Text Transformer /<br/>Frozen Pretrained CLIP VLM"]
    D -->|"FiLM 视觉特征调制"| B
    E["14-D 本体状态<br/>(6关节+TCP位速+夹爪+接触)"] --> F["策略网络<br/>ACT / Diffusion / Lang-ACT / CLIP-VLA"]
    B --> F
    D --> F
    F -->|"Action Chunk K=16<br/>(ah=4 闭环执行)"| G["6-DoF Jacobian IK<br/>+ 关节位置伺服"]
    G --> H["MuJoCo 4.0 UR5e 纯物理仿真<br/>(滑轨阻尼+静摩擦+自由刚体)"]
```

* **零上帝视角泄露**：策略仅观测双视角 RGB 与 14 维机械臂自身本体状态，绝不输入物体或抽屉真值坐标。
* **视觉编码器工程最佳实践**：ResNet18 全部 BatchNorm 替换为 **GroupNorm**（小 batch 与 EMA 下更稳定），配合 **SpatialSoftmax** 空间关键点池化与随机裁剪增强。
* **消费级显卡友好**：原生 PyTorch 实现，全程 `FP16 AMP` + GPU 侧 `uint8` 批量归一化，完美适配 RTX 2080 Ti（无需 BF16 / FlashAttention-2）。

---

## 核心实验结果总览（总计 690 轮独立物理闭环评估）

### 阶段 1：单物体双视角长程抽屉操作（180 轮配对闭环，同 100 条 DR 数据）

在全新未见的 20 个场景（`seed 50000–50019`）上，统一以 `action_horizon = 4` 进行 3 组严格基准测试：

| 策略（同 100 条 DR 数据 / `ah=4`） | `Nominal` (20 场) | `DR (物理+视觉)` (20 场) | `CamJitter ±3cm` (20 场) | 三组总计 (60 场) | 单场耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ACT (Front-Only)`**（单第三视角消融） | 90% (18/20) | 80% (16/20) | 95% (19/20) | 88.3% (53/60) | ~2.9 s |
| **`ACT (Dual-Cam)`**（第三 + 腕部第一视角） | **100% (20/20)** | **90% (18/20)** | **95% (19/20)** | **95.0% (57/60)** | **~2.7 s** |
| **`Diffusion Policy (Dual-Cam)`**（1D U-Net + DDIM） | 50% (10/20) | 25% (5/20) | 55% (11/20) | 43.3% (26/60) | ~18.0 s |

![阶段 1 基准对比图](runs/stage1_comparison.png)

### 阶段 2 & 3：3 物体自然语言操作（`FiLM Lang-ACT` 双种子 300 轮 vs 预训练 `CLIP-VLA v4` 180 轮）

桌面同时随机全排列摆放 **红方块 / 蓝方块 / 绿圆柱** 三个自由物体，模型必须听懂自然语言指令精准选出目标并避开干扰物：

| 评估基准（3 物体随机全排列） | `FiLM Lang-ACT` (双种子 60 场) | `FiLM Lang-ACT` (`seed 0`, 30 场) | 预训练 `CLIP-VLA v4` (30 场) |
| :--- | :---: | :---: | :---: |
| **`Nominal`（词表内常规指令）** | **91.7% (55/60)** · 误抓 **0.0%** | **93.3%** | **86.7% (26/30)**（红/绿 100%） |
| **`Held-out Paraphrase`（未见句式）** | **86.7% (52/60)** · 误抓 **1.7%** | **93.3%** | **86.7% (26/30)** |
| **`Open-Vocab Zero-Shot`（已知 3 物体的未见同义词指代）** | — | 33.3%（误抓 66.7%） | **83.3% (25/30，+50.0 pp！)** |
| **`DR`（物理 + 视觉双域随机化）** | 66.7% (40/60) | **73.3%** | **73.3% (22/30，追平！)** |
| **`CamJitter ±3cm`（外参标定偏移）** | **90.0% (54/60)** · 误抓 **5.0%** | **96.7%** | **83.3% (25/30)** |
| **`Shuffled Lang`（反事实打乱语言盲测）** | 0.0% (0/60) · 误抓 **91.7%** | 0.0%（误抓 100%） | **0.0%（误抓 100%）** |

| 阶段 2：多物体语言跟随与反事实盲测 | 阶段 3：封闭词表 `Lang-ACT` vs 预训练 `CLIP-VLA v4` |
| :---: | :---: |
| ![阶段 2 对比图](runs/stage2_lang_act/stage2_comparison.png) | ![阶段 3 VLA 对比图](runs/stage3_clip_vla_v4/vla_vs_lang_act.png) |

---

## 核心工程与科研发现（避坑复盘）

1. **腕部第一人称视角净增益明确**：严格控制变量下，双视角 ACT 较单第三视角在名义（+10 pp）与物理+视觉 DR（+10 pp）全面胜出，总计 **95.0% (57/60)**。
2. **重规划频率 (`action_horizon`) 决定精细铰接体成败**：零重训仅将 ACT 执行步长从 `8` 降到 `4`，名义成功率由 `60% → 100%`，DR 泛化由 `45% → 70%`。
3. **中等数据规模长程任务中 ACT 显著领先 Diffusion Policy**：1D U-Net Diffusion Policy 在全部三组测试中开抽屉均达 **100% (60/60)**，但在“开抽屉后转向抓随机方块”阶段掉点明显，且 12 步 DDIM 推理耗时为 ACT 的 6.5 倍；此外 DDIM 对 z-score 标准化动作的 `x0_pred` 截断需放宽至 `[-4.0, 4.0]`。
4. **反事实语言盲测实锤零捷径**：打乱语言指令后，`FiLM Lang-ACT` 目标成功率骤降至 **0.0% (0/60)** 且 **91.7%** 忠实抓取了错误指令对应的物体，彻底排除位置记忆作弊。
5. **四代 `CLIP-VLA` 攻坚与 CVAE 捷径根治（56.7% → 86.7% / Open-Vocab 83.3%）**：完整定位并攻克了 512 维噪声维度灾难（$\sqrt{512}\times 0.03 = 0.673 > d_{\text{red-blue}}=0.551$）、小句式高维过拟合以及 **CVAE 潜变量捷径泄露**；最终 `CLIP-VLA v4`（CLIP 零样本语义原型对齐 + 256 维可学习原型字典 + `--no-cvae`）在开放词表零样本测试上以 **83.3% 碾压固定词表 `Lang-ACT`（33.3%）整整 +50.0 pp**，同时 `DR`（73.3%）完全追平、`Shuffled Lang` 达到 0.0% / 100% 忠实语言跟随。

---

## 仓库目录结构

```text
UR5-VisuoDrawer/
├── assets/ur5e/                    # MuJoCo Menagerie 官方 UR5e 3D 模型与许可证
├── ur5_visuodrawer/
│   ├── scene_builder.py            # 阶段 1 单物体 UR5e + 双相机 + 抽屉工作室级 MJCF 生成器
│   ├── scene_builder_lang.py       # 阶段 2/3 三物体乱序 MJCF 生成器
│   ├── env.py / env_lang.py        # Gymnasium 环境（6-DoF IK、双视角渲染、物理+视觉 DR、外参偏移）
│   ├── expert.py / expert_lang.py  # 接触触发纯物理长程专家（仅用于示范采集）
│   ├── dataset.py                  # HDF5 视觉数据集采集与内存缓存 Dataset
│   ├── models/
│   │   ├── vision_encoder.py       # GroupNorm ResNet18 + SpatialSoftmax 双相机编码器
│   │   ├── act.py                  # 原生 PyTorch ACT（CVAE + Transformer Action Chunking）
│   │   ├── diffusion.py            # 原生 PyTorch Diffusion Policy（1D U-Net + DDIM）
│   │   ├── lang_act.py             # 原生 PyTorch FiLM Language-Conditioned ACT
│   │   └── clip_vla.py             # 预训练开源 openai/clip-vit-base-patch32 CLIP-VLA
│   ├── train.py / eval.py / cli.py # 阶段 1 统一训练、闭环评估与命令行入口
│   ├── stage2_pipeline.py          # 阶段 2 多物体语言采集、训练、5 组评估套件与画图
│   ├── stage3_vla_pipeline.py      # 阶段 3 预训练 CLIP-VLA 训练与开放词表零样本评测
│   ├── analyze.py                  # 阶段 1 对比柱状图生成器
│   └── web_ui.py                   # Gradio 实时流式自然语言交互控制台
├── tests/                          # 10 项全链路单元测试（全部通过）
├── docs/                           # 三阶段完整科研报告与高清演示 GIF/截图
└── runs/                           # 690 轮逐回合评估 JSON、训练曲线 CSV、对比图与精选 MP4
```

---

## 快速安装与复现（Windows PowerShell / Linux）

```powershell
# 1. 创建虚拟环境并安装 CUDA 版 PyTorch 与依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install mujoco gymnasium numpy scipy "imageio[ffmpeg]" matplotlib pillow tqdm h5py pytest gradio transformers safetensors accelerate

# 2. 运行全部 10 项单元测试
.\.venv\Scripts\python.exe -m pytest -v

# 3. 启动实时流式自然语言交互控制台（浏览器打开 http://127.0.0.1:7860）
.\.venv\Scripts\python.exe -m ur5_visuodrawer.web_ui

# 4. 复现阶段 1（ACT vs Diffusion & 单/双视角消融）
.\.venv\Scripts\python.exe -m ur5_visuodrawer.cli collect --out data/demos_dualcam_dr100.h5 --episodes 100
.\.venv\Scripts\python.exe -m ur5_visuodrawer.cli train --method act --camera-mode dual --data data/demos_dualcam_dr100.h5 --out runs/stage1_act_dual --epochs 40 --batch-size 64 --lr 2e-4 --device cuda:0
.\.venv\Scripts\python.exe -m ur5_visuodrawer.cli eval --ckpt runs/stage1_act_dual/checkpoints/best_ema.pt --out runs/stage1_act_dual/eval_nominal --episodes 20 --action-horizon 4 --device cuda:0

# 5. 复现阶段 2（3 物体多任务自然语言 FiLM Lang-ACT）
.\.venv\Scripts\python.exe -m ur5_visuodrawer.stage2_pipeline collect --out data/demos_stage2_lang180.h5 --per-obj 60
.\.venv\Scripts\python.exe -m ur5_visuodrawer.stage2_pipeline train --data data/demos_stage2_lang180.h5 --out runs/stage2_lang_act --epochs 50 --batch-size 64 --lr 2e-4 --device cuda:0
.\.venv\Scripts\python.exe -m ur5_visuodrawer.stage2_pipeline eval-suite --ckpt runs/stage2_lang_act/checkpoints/best_ema.pt --out runs/stage2_lang_act --per-obj 10 --device cuda:0

# 6. 复现阶段 3（预训练开源 CLIP-VLA v4：零样本原型对齐 + 无 CVAE 捷径）
.\.venv\Scripts\python.exe -m ur5_visuodrawer.stage3_vla_pipeline train --data data/demos_stage2_lang180.h5 --out runs/stage3_clip_vla_v4 --epochs 45 --batch-size 64 --lr 2e-4 --prototype-grounding --no-cvae --device cuda:0
.\.venv\Scripts\python.exe -m ur5_visuodrawer.stage3_vla_pipeline eval-suite --ckpt runs/stage3_clip_vla_v4/checkpoints/best_ema.pt --lang-act-ckpt runs/stage2_lang_act/checkpoints/best_ema.pt --out runs/stage3_clip_vla_v4 --per-obj 10 --device cuda:0
```

---

## 局限性与下一步工作 (Limitations & Future Work)

为保证实验边界透明，当前版本明确界定以下范围与后续演进方向：

1. **开放词汇指代 vs 全新物体泛化**：`CLIP-VLA v4` 的 `83.3%` 评测的是**已知三类工作台物体（红方块 / 蓝方块 / 绿圆柱）的未见同义词指代泛化**（如 `"crimson box"`、`"emerald pillar"`），而非零样本抓取全新第 4 类物体；目前已在 `CLIPTextEmbedder.ground_instruction()` 与 Web UI 中补充了 **OOD 语义相似度拒识阈值（`0.46`）**，对 `"yellow banana"` 等陌生目标会主动拒绝执行而非强行误抓。
2. **严格零误抓门槛**：`UR5LangDrawerEnv` 现已在成功判定中强制要求 `not wrong_object_grasp` 且抽屉内无非目标物体（对历史全部 1,020+ 轮已存档评测 JSON 复核显示，此前所有记为 `success` 的回合均满足零误抓，`both_succ_and_wrong = 0`）。
3. **自由度、布局与 Sim2Real 边界**：当前策略输出 4-DoF 末端动作（`[dx, dy, dz, gripper]`，姿态固定向下），桌面物体在 3 个分离槽位间全排列并叠加 `±1.8 cm` 扰动；尚未覆盖 6-DoF 任意抓取姿态、密集堆叠遮挡、未见抽屉几何结构与真机 UR5e 迁移，这将作为后续真机实验的核心工作。

---

## 致谢与上游资产

* **UR5e 机械臂模型**：[Google DeepMind MuJoCo Menagerie (`universal_robots_ur5e`)](https://github.com/google-deepmind/mujoco_menagerie/tree/main/universal_robots_ur5e)（许可证保留于 [assets/ur5e/LICENSE](assets/ur5e/LICENSE)）。
* **预训练语言-视觉主干**：[OpenAI CLIP (`openai/clip-vit-base-patch32`)](https://huggingface.co/openai/clip-vit-base-patch32)。
* **算法参考**：ACT (Zhao et al., RSS 2023)、Diffusion Policy (Chi et al., RSS 2023)。
