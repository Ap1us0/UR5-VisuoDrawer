# UR5-VisuoDrawer

基于 **MuJoCo + PyTorch (CUDA)** 的 **UR5e 端到端双视角视觉长程抽屉操作与自然语言 VLA** 研究项目：纯真实物理接触（无任何物体绑定作弊）、零上帝视角物体真值输入，完整覆盖：
1. **阶段 1**：原生 PyTorch **ACT vs Diffusion Policy** 对比 + **单/双视角消融** + 物理/视觉 DR + 外参标定偏移 OOD；
2. **阶段 2**：**3 物体乱序 + 自然语言条件 `FiLM Lang-ACT`**（双随机种子 300 轮闭环 + 反事实打乱语言盲测）；
3. **阶段 3**：**预训练开源 `CLIP-VLA` 开放词表零样本语言泛化对比** + **Gradio 实时流式自然语言交互控制台**。

[阶段 1 报告](docs/stage1_report.md) · [阶段 2 报告](docs/stage2_report.md) · [阶段 3 VLA 报告](docs/stage3_vla_report.md)

---

## 演示效果（双视角 MuJoCo 纯物理闭环：左第三视角 | 右腕部第一视角）

| 阶段 1：双视角 ACT（物理+视觉 DR 90%） | 阶段 2：多物体自然语言 `FiLM Lang-ACT`（91.7%） | 阶段 3：预训练 `CLIP-VLA`（开放词表零样本！） |
| :---: | :---: | :---: |
| ![Stage 1 ACT DR](docs/assets/demo_stage1_act_dr.gif) | ![Stage 2 Lang-ACT](docs/assets/demo_stage2_lang_act.gif) | ![Stage 3 CLIP-VLA Open-Vocab](docs/assets/demo_stage3_clip_vla_openvocab.gif) |

---

## 核心实验结果一览（总计 690 轮独立物理闭环评估）

### 阶段 1：单物体双视角长程抽屉操作（180 轮配对闭环，同 100 条 DR 数据）

| 策略（`action_horizon=4`） | `Nominal` (20 场) | `DR (物理+视觉)` (20 场) | `CamJitter ±3cm` (20 场) | 三组总计 (60 场) | 单场耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`ACT (Front-Only)`**（单第三视角消融） | 90% (18/20) | 80% (16/20) | 95% (19/20) | 88.3% (53/60) | ~2.9 s |
| **`ACT (Dual-Cam)`**（第三 + 腕部第一视角） | **100% (20/20)** | **90% (18/20)** | **95% (19/20)** | **95.0% (57/60)** | **~2.7 s** |
| **`Diffusion Policy (Dual-Cam)`**（1D U-Net + DDIM） | 50% (10/20) | 25% (5/20) | 55% (11/20) | 43.3% (26/60) | ~18.0 s |

![阶段 1 基准对比图](runs/stage1_comparison.png)

### 阶段 2 & 3：3 物体自然语言操作（`FiLM Lang-ACT` 双种子 300 轮 vs 预训练 `CLIP-VLA` 180 轮）

| 评估基准（3 物体随机全排列） | `FiLM Lang-ACT` (双种子 60 场) | `FiLM Lang-ACT` (`seed 0`, 30 场) | 预训练 `CLIP-VLA` (30 场) |
| :--- | :---: | :---: | :---: |
| **`Nominal`（词表内常规指令）** | **91.7% (55/60)** · 误抓 0.0% | **93.3%** | 56.7% |
| **`Held-out Paraphrase`（未见句式）** | **86.7% (52/60)** · 误抓 1.7% | **93.3%** | 53.3% |
| **`Open-Vocab Zero-Shot`（全未见同义词）** | — | 33.3%（误抓 63.3%） | **56.7%（+23.4 pp，误抓 23.3%）** |
| **`DR`（物理 + 视觉双域随机化）** | 66.7% (40/60) | **73.3%** | 66.7% |
| **`CamJitter ±3cm`（外参标定偏移）** | **90.0% (54/60)** · 误抓 5.0% | **96.7%** | 60.0% |
| **`Shuffled Lang`（反事实打乱语言）** | 0.0% (0/60) · 误抓 **91.7%** | 0.0%（误抓 100%） | 10.0%（误抓 73.3%） |

![阶段 3 VLA 对比图](runs/stage3_clip_vla/vla_vs_lang_act.png)

---

## 快速运行与交互式 Web 控制台（PowerShell）

```powershell
cd D:\UR5-VisuoDrawer
$py = ".\.venv\Scripts\python.exe"

# 1. 启动实时流式自然语言交互控制台（浏览器打开 http://127.0.0.1:7860）
& $py -m ur5_visuodrawer.web_ui

# 2. 运行全部 8 项单元测试（阶段 1/2/3 环境、专家、ACT、Diffusion、Lang-ACT、CLIP-VLA、Web UI）
& $py -m pytest -v

# 3. 阶段 1 / 2 / 3 训练与评估入口
& $py -m ur5_visuodrawer.cli --help
& $py -m ur5_visuodrawer.stage2_pipeline --help
& $py -m ur5_visuodrawer.stage3_vla_pipeline --help
```
