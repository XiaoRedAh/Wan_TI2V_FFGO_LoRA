# Wan TI2V FFGO LoRA — PVTT 产品视频定制

基于 [FFGO (First Frame Is the Place to Go)](https://arxiv.org/abs/2511.15700) 论文，在 **Wan2.2-TI2V-5B** 上实现 LoRA 微调，用于电商 PVTT（Product Video Template Transformation）场景：用户提供产品图 + 宣传模板视频 → 模型生成以该产品为主角的同类宣传视频。

同时支持 **Wan2.2-I2V-A14B + FFGO 官方 LoRA 权重**的评估对比。

---

## 1. 项目结构

```
Wan_TI2V_FFGO_LoRA/
├── configs/                        # 所有 YAML 配置集中管理
│   ├── train_ffgo.yaml             #   训练配置（模型路径/数据路径/LoRA 参数）
│   ├── infer_ffgo.yaml             #   推理配置（compare 用）
│   ├── eval_ffgo.yaml              #   评估配置（TI2V-5B 评估）
│   ├── eval_metrics.yaml           #   量化指标评估配置
│   ├── i2v_14b.yaml                #   I2V-14B 评估配置
│   ├── ffgo_dataset_pipeline.yaml  #   训练数据构建流水线配置
│   ├── platforms.yaml              #   平台路径（H800/RTX5090）
│   └── base.yaml                   #   基础配置
│
├── scripts/                        # 所有 Shell/Python 入口脚本
│   ├── train.sh                    #   ★ 训练（读 YAML → accelerate launch）
│   ├── compare.sh                  #   ★ 对比权重（遍历 checkpoint → 推理 2 样本）
│   ├── eval.sh                     #   ★ 评估权重（遍历 batch + LoRA → 推理）
│   ├── eval_i2v.sh                 #   ★ I2V-14B 评估（遍历 batch → 推理）
│   ├── eval_metrics.py             #   ★ 量化指标（CLIP-I/DINO-I/VBench）
│   ├── infer_ffgo_videoxfun.sh     #   推理引擎（TI2V-5B，调 infer_ti2v.py）
│   ├── infer_ti2v.py               #   TI2V-5B 推理 Python（独立，无训练依赖）
│   ├── infer_i2v.sh                #   推理引擎（I2V-14B，调 infer_i2v_batch.py）
│   ├── infer_i2v_batch.py          #   I2V-14B 推理 Python（batch JSON → Pipeline）
│   ├── ffgo_dataset_pipeline.py    #   训练数据构建流水线（对齐全论文逻辑）
│   ├── prepare_training_data.py    #   训练数据合并工具
│   ├── prepare_eval_dataset.py     #   评估数据准备工具
│   └── check_line_endings.sh       #   CRLF→LF 检查工具
│
├── slurm/                          # Slurm 提交脚本
│   ├── train.sbatch                #   训练
│   ├── compare.sbatch              #   对比权重
│   ├── eval.sbatch                 #   评估（TI2V-5B）
│   ├── eval_i2v.sbatch             #   评估（I2V-14B）
│   ├── eval_metrics.sbatch         #   量化指标评估
│   └── prepare_eval_dataset.sbatch #   评估数据准备
│
├── FFGO-Video-Customization/       # FFGO 官方仓库（VideoX-Fun 框架）
│   └── VideoX-Fun/
│       ├── config/wan2.2/          #   模型配置文件（wan_civitai_5b.yaml / i2v.yaml）
│       └── scripts/wan2.2/         #   训练/推理 Python 脚本（原始代码）
│
├── data/                           # 数据目录
│   ├── raw/training/               #   原始视频 + object_list.jsonl
│   └── prepared/training/          #   处理好的训练数据（videos/ + combined_images/ + train_data.json）
│
├── docs/                           # 文档
│   ├── Evaluation_Metrics_Research.md
│   ├── FFGO_Pipeline_Code_Review.md
│   ├── FFGO_Training_Code_Deep_Dive.md
│   ├── FFGO_Training_Dataset_Construction_Research.md
│   ├── FFGO_Training_QA.md
│   └── OpenRouter_Feasibility_Report.md
│
└── eval_compare_2samples.json      # 权重对比用的 2 样本配置
```

### 核心代码文件

| 文件 | 作用 |
|------|------|
| `scripts/train.sh` | 训练入口，读 `configs/train_ffgo.yaml`，调 VideoX-Fun 的 `train_lora_transition.py` |
| `scripts/infer_ti2v.py` | TI2V-5B 推理引擎（独立，~150 行），替代官方 `infer_lora_transition.py` 中的硬编码问题 |
| `scripts/eval.sh` | 评估脚本，遍历 batch_id + LoRA 列表，调 `infer_ffgo_videoxfun.sh` |
| `scripts/eval_metrics.py` | 量化指标计算（CLIP-I / DINO-I / VBench），可在 GPU 上运行 |
| `scripts/ffgo_dataset_pipeline.py` | 训练数据构建流水线，从原始视频 → FFGO 训练数据（VLM 对象提取/背景清理/合成首帧/Caption） |
| `configs/train_ffgo.yaml` | 训练配置（模型路径、数据集路径、LoRA rank/alpha、epochs 等） |

---

## 2. 环境配置

### 2.1 Conda 环境

```bash
conda create -n ffgo_train python=3.10 -y
conda activate ffgo_train
```

### 2.2 安装依赖

```bash
# 基础依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install diffusers accelerate transformers omegaconf einops opencv-python pillow pyyaml

# 流水线额外依赖
pip install google-genai requests        # Gemini API
pip install open_clip_torch               # CLIP-I 指标
pip install vbench                        # VBench 指标（可选）

# FFGO-Video-Customization 依赖
cd FFGO-Video-Customization
bash setup.sh
```

### 2.3 远程服务器环境

服务器上已配置好 `ffgo_train` conda 环境，路径为 `/home/hxiaoap/.conda/envs/ffgo_train`。所有 sbatch 脚本使用以下模块：

```bash
module load Anaconda3/2023.09-0
module load cuda12.2/toolkit/12.2.2
```

---

## 3. 模型下载

### 3.1 Wan2.2-TI2V-5B（本项目训练/推理用）

```bash
pip install huggingface_hub
huggingface-cli download Wan-AI/Wan2.2-TI2V-5B --local-dir /home/hxiaoap/models/Wan2.2-TI2V-5B
```

### 3.2 Wan2.2-I2V-A14B（FFGO 原论文 baseline）

```bash
huggingface-cli download Wan-AI/Wan2.2-I2V-A14B --local-dir /home/hxiaoap/models/Wan2.2-I2V-A14B
```

### 3.3 FFGO 官方 LoRA 权重（I2V-14B 评估用）

```bash
huggingface-cli download Video-Customization/FFGO-Lora-Adapter --local-dir /home/hxiaoap/models/FFGO-Lora-Adapter
```

---

## 4. 功能与调用关系

### 4.1 数据构建（训练数据准备）

```
原始视频 + object_list.jsonl
  → scripts/ffgo_dataset_pipeline.py (VLM 提取/背景清理/合成/Caption)
  → data/prepared/training/{videos/, combined_images/, train_data.json}
```

配置：`configs/ffgo_dataset_pipeline.yaml`

VLM 支持两种后端（`vlm.provider`）：
- `"openrouter"` — OpenRouter 聚合网关（默认，支付宝/微信可充值）
- `"gemini"` — Google 官方 Gemini API

### 4.2 训练（TI2V-5B LoRA）

```
slurm/train.sbatch → scripts/train.sh → accelerate launch train_lora_transition.py
```

配置：`configs/train_ffgo.yaml`

### 4.3 权重对比（快速筛选最佳 checkpoint）

```
slurm/compare.sbatch → scripts/compare.sh → infer_ffgo_videoxfun.sh → infer_ti2v.py
                      ↑ 遍历 checkpoint 列表          ↑ 每个跑 2 个样本
```

配置：`configs/infer_ffgo.yaml`（LoRA 路径 + checkpoint 列表）

### 4.4 批次评估（TI2V-5B，含全量 199 任务）

```
slurm/eval.sbatch → scripts/eval.sh → infer_ffgo_videoxfun.sh → infer_ti2v.py
                     ↑ 遍历 batch + LoRA          ↑ 每个 batch ~30 样本
```

配置：`configs/eval_ffgo.yaml`

### 4.5 批次评估（I2V-14B，FFGO 官方权重）

```
slurm/eval_i2v.sbatch → scripts/eval_i2v.sh → scripts/infer_i2v.sh → infer_i2v_batch.py
                          ↑ 遍历 batch              ↑ 双 LoRA (low+high)
```

配置：`configs/i2v_14b.yaml`

### 4.6 分辨率模式（`--resolution_mode`）

所有推理脚本支持 `--resolution_mode`，**默认 `match_source`**。三种配置方式（优先级从高到低）：

1. 环境变量：`RESOLUTION_MODE=fixed sbatch slurm/eval.sbatch`
2. YAML 配置：`resolution_mode: "match_source"`（`eval_ffgo.yaml` / `infer_ffgo.yaml` / `i2v_14b.yaml`）
3. 代码默认值：`match_source`

| 模式 | 行为 | 适用场景 |
|------|------|---------|
| `match_source`（**默认**） | 从 `easy.json` 查找源视频原始分辨率，snap 到 VAE 压缩比整数倍 | PVTT 评估（与原视频分辨率一致） |
| `fixed` | 使用 YAML 或 CLI 指定的固定分辨率 | 快速测试、统一输出 |

**Snap 规则**：管道 mask 子采样 `[::2,::2]` 要求 H/W 能被 `压缩比×2` 整除。
- TI2V-5B: step=32 → 856→832, 480→480, 720→704, 1280→1280
- I2V-14B: step=16 → 856→848, 480→480, 720→720, 1280→1280

### 4.8 量化指标评估

```
slurm/eval_metrics.sbatch → scripts/eval_metrics.py
                              ↑ CLIP-I + DINO-I + VBench (6 dims)
```

配置：`configs/eval_metrics.yaml`

### 4.9 调用关系总图

```
训练:               train.sbatch        → train.sh              → VideoX-Fun train_lora_transition.py

对比权重 (5B):      compare.sbatch      → compare.sh            → infer_ffgo_videoxfun.sh → infer_ti2v.py
评估权重 (5B):      eval.sbatch         → eval.sh               → infer_ffgo_videoxfun.sh → infer_ti2v.py
评估权重 (14B):     eval_i2v.sbatch     → eval_i2v.sh           → infer_i2v.sh            → infer_i2v_batch.py

量化指标:           eval_metrics.sbatch → eval_metrics.py       (CLIP-I / DINO-I / VBench)
```

---

## 5. 启动教程

所有任务通过 `sbatch` 提交到 H800 GPU 集群。

### 5.1 训练

```bash
# 配置 configs/train_ffgo.yaml 后
sbatch slurm/train.sbatch

# 监控
squeue -u $USER
tail -f logs/ffgo_lora_*.log
```

### 5.2 权重对比（快速筛选）

```bash
# 配置 configs/infer_ffgo.yaml 的 compare_lora_base + compare_checkpoints
sbatch slurm/compare.sbatch

# 输出: /home/hxiaoap/.../inference_compare/step_{ckpt}/sample/
```

### 5.3 评估（TI2V-5B）

```bash
# 跑配置的 batch_id
sbatch slurm/eval.sbatch

# 跑全量（19 个 batch，约 10+ 小时，建议分多次提交）
BATCH_ID=all sbatch slurm/eval.sbatch

# 指定 batch
BATCH_ID=5 sbatch slurm/eval.sbatch
```

### 5.4 评估（I2V-14B）

```bash
sbatch slurm/eval_i2v.sbatch          # 单 batch
BATCH_ID=all sbatch slurm/eval_i2v.sbatch  # 全量
```

### 5.5 量化指标计算

```bash
# 默认跑 configs/eval_metrics.yaml 配置的模型/batch
sbatch slurm/eval_metrics.sbatch

# 快速切换（环境变量覆盖）
EVAL_MODEL=ti2v_5b EVAL_CKPT=700 EVAL_BATCH=0 sbatch slurm/eval_metrics.sbatch
EVAL_MODEL=i2v_14b EVAL_BATCH=0 sbatch slurm/eval_metrics.sbatch
```

---

## 6. 路径配置速查

### 6.1 远程 H800 服务器

| 类别 | 路径 |
|------|------|
| **项目根目录** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA` |
| **TI2V-5B 模型** | `/home/hxiaoap/models/Wan2.2-TI2V-5B` |
| **I2V-14B 模型** | `/home/hxiaoap/models/Wan2.2-I2V-A14B` |
| **FFGO 官方 LoRA** | `/home/hxiaoap/models/FFGO-Lora-Adapter/` (low_noise_lora.safetensors + high_noise_lora.safetensors) |
| **训练数据（输入）** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/data/prepared/training/` |
| **评估数据** | `/home/hxiaoap/pvtt_evaluation_datasets/` |
| **评估 batch 配置** | `/home/hxiaoap/pvtt_eval_ffgo_prepared/infer_configs/batch_XXX.json` |
| **TI2V-5B 训练权重** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/models/ffgo_lora_ti2v5b_v2/checkpoint-XXX.safetensors` |
| **TI2V-5B 评估输出** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/pvtt_eval_results/` |
| **I2V-14B 评估输出** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/pvtt_eval_i2v_results/` |
| **指标报告输出** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/metric_reports/` |
| **权重对比输出** | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/inference_compare/` |
| **Conda 环境** | `/home/hxiaoap/.conda/envs/ffgo_train` |

### 6.2 配置文件与对应功能

| 配置文件 | 对应功能 | 被谁读取 |
|---------|---------|---------|
| `configs/train_ffgo.yaml` | 训练 | `scripts/train.sh`, `slurm/train.sbatch` |
| `configs/infer_ffgo.yaml` | 权重对比 | `scripts/compare.sh`, `scripts/infer_ffgo_videoxfun.sh` |
| `configs/eval_ffgo.yaml` | TI2V-5B 评估 | `scripts/eval.sh`, `slurm/eval.sbatch` |
| `configs/i2v_14b.yaml` | I2V-14B 评估 | `scripts/eval_i2v.sh`, `scripts/infer_i2v.sh` |
| `configs/eval_metrics.yaml` | 量化指标 | `scripts/eval_metrics.py`, `slurm/eval_metrics.sbatch` |
| `configs/ffgo_dataset_pipeline.yaml` | 数据构建 | `scripts/ffgo_dataset_pipeline.py` |

### 6.3 关键可配置参数

| 参数 | 位置 | 说明 |
|------|------|------|
| 数据集路径 | `train_ffgo.yaml` → `dataset_dir` / `dataset_meta` | 训练数据目录 + train_data.json |
| LoRA rank | `train_ffgo.yaml` → `rank` / `network_alpha` | LoRA 低秩分解维度 |
| 训练 epochs | `train_ffgo.yaml` → `epochs` | 训练 epoch 数 |
| 输出目录 | `train_ffgo.yaml` → `output_dir` | 训练权重保存路径 |
| 评估 LoRA 列表 | `eval_ffgo.yaml` → `eval_lora_steps` | 要评估的 checkpoint 步数列表 |
| 评估 batch | `eval_ffgo.yaml` → `batch_id` | sbatch 默认跑的 batch |
| 评估模型类型 | `eval_metrics.yaml` → `eval_run.model` | `ti2v_5b` 或 `i2v_14b` |
| 评估 checkpoint | `eval_metrics.yaml` → `eval_run.checkpoint` | TI2V-5B 的 checkpoint 步数 |
| 评估 batch | `eval_metrics.yaml` → `eval_run.batch_id` | 哪个 batch 的结果 |
| VLM provider | `ffgo_dataset_pipeline.yaml` → `vlm.provider` | `openrouter` 或 `gemini` |
| SAM2 开关 | `ffgo_dataset_pipeline.yaml` → `sam2.enabled` | 是否启用 SAM2 后处理 |
| 分辨率模式 | `eval_ffgo.yaml` / `infer_ffgo.yaml` / `i2v_14b.yaml` → `resolution_mode` | `match_source`（跟随源视频）或 `fixed`（固定分辨率） |
| 源分辨率映射 | `eval_ffgo.yaml` / `infer_ffgo.yaml` / `i2v_14b.yaml` → `eval_json` | easy.json 路径（match_source 模式查源视频分辨率用） |

---

*最后更新：2026-05-24*
