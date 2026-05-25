# FFGO 训练代码完整深入讲解

> **模型**: Wan2.2-TI2V-5B + LoRA rank=128
> **框架**: VideoX-Fun（阿里 Wan 系列视频生成模型训练框架）
> **训练模式**: TI2V (Text+Image to Video), `boundary_type=full` (单Transformer)

---

## 目录

1. [VideoX-Fun 框架介绍](#1-videox-fun-框架介绍)
2. [训练代码文件清单与作用](#2-训练代码文件清单与作用)
3. [整体训练流程全景图](#3-整体训练流程全景图)
4. [数据加载与处理详解](#4-数据加载与处理详解)
5. [Bucket 采样机制详解](#5-bucket-采样机制详解)
6. [模型架构与 LoRA 注入](#6-模型架构与-lora-注入)
7. [训练循环与 Loss 计算](#7-训练循环与-loss-计算)
   - [7.3 Loss 函数深度讲解](#73-loss-函数深度讲解)
     - [7.3.1 数据维度全景](#731-数据维度全景)
     - [7.3.2 Loss 计算：对所有维度做 MSE 平均](#732-loss-计算对所有维度做-mse-平均)
     - [7.3.3 可视化：一个 Loss 值包含了什么](#733-可视化一个-loss-值包含了什么)
     - [7.3.4 反向传播：梯度如何流动](#734-反向传播梯度如何流动)
     - [7.3.5 离群值过滤的作用](#735-离群值过滤-threshold50-的作用)
     - [7.3.6 时间步权重的作用](#736-时间步权重-weighting-的作用)
     - [7.3.7 Flow Matching Loss 的物理含义](#737-flow-matching-loss-的物理含义)
8. [验证与 Checkpoint 保存](#8-验证与-checkpoint-保存)
9. [分辨率与帧长：代码做了什么、你还需要做什么](#9-分辨率与帧长代码做了什么你还需要做什么)
   - [9.4 两次 Resize 深度解析](#94-两次-resize-深度解析为什么不能一次到位)
   - [9.5 Bucket 缩放机制详解](#95-bucket-缩放机制详解video_sample_size-的作用)
   - [9.6 最终训练分辨率到底是多少？](#96-最终训练分辨率到底是多少是由什么参数决定的)
   - [9.7 为什么一定要两次 Resize？](#97-为什么一定要两次-resize为什么不直接从原始分辨率分桶)
   - [9.8 官方 11 个训练示例的实际参数](#98-官方-11-个训练示例的实际参数)
   - [9.9 分辨率转换速查表](#99-分辨率转换速查表)
   - [9.10 训练数据的分辨率是统一的还是各不相同的？](#910-最终确认你的训练数据的分辨率是统一的还是各不相同的)
10. [附录：关键代码速查](#10-附录关键代码速查)

---

## 1. VideoX-Fun 框架介绍

### 1.1 什么是 VideoX-Fun？

**VideoX-Fun** 是 FFGO 论文作者团队（也是阿里 Wan 系列模型的开源社区贡献者）开发的一个**视频生成模型训练和推理框架**。它不是阿里官方的 Wan 训练框架，而是社区开发的功能更丰富的第三方框架。

```mermaid
graph TB
    subgraph "VideoX-Fun 框架能力"
        A["支持多种模型"] --> A1["Wan2.1 T2V/I2V"]
        A --> A2["Wan2.2 T2V/I2V/TI2V/S2V"]
        A --> A3["CogVideoX"]
        A --> A4["Flux"]
        A --> A5["QwenImage"]
        
        B["训练能力"] --> B1["LoRA 微调"]
        B --> B2["Full Fine-tuning"]
        B --> B3["Control 训练"]
        B --> B4["Reward LoRA"]
        
        C["推理能力"] --> C1["标准推理"]
        C --> C2["Inpaint 推理"]
        C --> C3["Control 推理"]
        C --> C4["VACE 推理"]
        
        D["数据处理"] --> D1["Bucket 采样"]
        D --> D2["多分辨率训练"]
        D --> D3["视频 Caption"]
    end
```

### 1.2 为什么 FFGO 使用 VideoX-Fun？

| 原因 | 说明 |
|------|------|
| **原生支持 Wan2.2** | VideoX-Fun 是最早支持 Wan2.2 系列模型的第三方框架之一 |
| **灵活的 LoRA 支持** | 支持自定义 LoRA 目标模块（k, v, q, o, ffn.0, ffn.2） |
| **TI2V 训练模式** | 专门支持 Wan2.2 TI2V 5B 的 Text+Image to Video 训练 |
| **Bucket 采样** | 支持多宽高比混合训练，自动分组 |
| **MoE 分界训练** | 支持 Wan2.2 I2V-A14B 的高低噪声双 Transformer 分别训练 |
| **内存优化** | 支持 gradient checkpointing、low_vram、VAE mini batch |

### 1.3 项目目录结构

```
FFGO-Video-Customization/
├── VideoX-Fun/                        # ← VideoX-Fun 框架核心
│   ├── config/wan2.2/
│   │   ├── wan_civitai_5b.yaml        # TI2V-5B 模型配置
│   │   └── wan_civitai_i2v.yaml       # I2V-14B 模型配置
│   ├── scripts/wan2.2/
│   │   ├── train_lora_transition.py   # ★ 核心训练脚本（5B TI2V）
│   │   ├── train_lora_transition_14b.py  # 14B I2V 训练脚本
│   │   └── train_lora_transition.sh   # 训练启动 Shell
│   ├── videox_fun/
│   │   ├── data/
│   │   │   ├── dataset_transition.py  # ★ 训练数据集类
│   │   │   └── bucket_sampler.py      # ★ Bucket 采样器
│   │   ├── models/
│   │   │   ├── wan_transformer3d.py   # Wan DiT Transformer
│   │   │   ├── wan_vae.py             # VAE (3D Autoencoder)
│   │   │   ├── wan_vae3_8.py          # VAE 3.8 版本（TI2V 5B 使用）
│   │   │   └── wan_text_encoder.py    # T5 文本编码器
│   │   ├── pipeline/
│   │   │   ├── pipeline_wan2_2_ti2v.py  # TI2V Pipeline
│   │   │   └── pipeline_wan2_2.py       # 基础 Pipeline
│   │   └── utils/
│   │       ├── lora_utils_select.py   # ★ LoRA 创建/合并/卸载
│   │       ├── discrete_sampler.py    # 时间步采样器
│   │       └── utils.py               # 工具函数
│   └── ...
├── Data/train/                        # 官方训练数据（11个示例）
├── combine_materials.py               # 拼合首帧制作工具
└── ...
```

---

## 2. 训练代码文件清单与作用

### 2.1 核心代码文件（★标记）

| 文件 | 行数 | 核心作用 |
|------|------|---------|
| **`train_lora_transition.py`** ★ | ~2030 | 训练主脚本：参数解析、模型加载、训练循环、loss计算、checkpoint保存 |
| **`dataset_transition.py`** ★ | ~990 | 数据集类：读取 JSON 元数据、加载视频/图像、resize处理、前4帧替换为参考图像 |
| **`bucket_sampler.py`** ★ | ~390 | Bucket 采样器：按宽高比分桶、确保同 batch 内宽高比一致 |
| **`lora_utils_select.py`** ★ | ~860 | LoRA 模块定义、网络创建、权重合并/卸载 |
| **`pipeline_wan2_2_ti2v.py`** ★ | ~730 | TI2V 推理 Pipeline：文本编码、VAE编解码、去噪循环 |
| **`discrete_sampler.py`** | ~52 | 时间步索引采样（支持分布式 uniform sampling） |

### 2.2 辅助/配置文件

| 文件 | 作用 |
|------|------|
| `wan_civitai_5b.yaml` | TI2V 5B 模型配置（VAE类型、压缩比、Transformer结构、调度器参数） |
| `wan_civitai_i2v.yaml` | I2V 14B 模型配置（MoE分界、两个Transformer子路径） |
| `train_lora_transition.sh` | 训练启动 Shell 脚本，设置环境变量和 accelerate 命令 |
| `train_lora_transition_14b.sh` | 14B 版本的启动脚本（含 `--boundary_type=high/low` 分别训练） |
| `pipeline_wan2_2.py` | Wan2.2 基础 Pipeline（I2V/T2V 使用） |
| `wan_transformer3d.py` | Wan 3D DiT Transformer 模型定义 |
| `wan_vae3_8.py` | TI2V 5B 使用的 VAE 3.8 版本（空间压缩比=16） |
| `utils.py` | `get_image_to_video_latent()` 等工具函数 |

### 2.3 你的项目级文件（在 FFGO 目录上层）

| 文件 | 作用 |
|------|------|
| `train_ffgo_videoxfun.sh` | 你的训练启动脚本（在远程服务器上，本地未见） |
| `configs/train_ffgo.yaml` | 你的训练配置（模型路径、数据路径、rank等） |
| `configs/platforms.yaml` | 平台配置（H800/RTX5090 的不同路径） |
| `slurm/train_ffgo_videoxfun.sbatch` | Slurm 批处理提交脚本 |
| `scripts/train.sh` | 配置解析器，读取 YAML 并调用 train_ffgo_videoxfun.sh |

---

## 3. 整体训练流程全景图

```mermaid
flowchart TD
    subgraph INIT["1. 初始化阶段"]
        A1["解析命令行参数"] --> A2["加载 YAML 配置\n(wan_civitai_5b.yaml)"]
        A2 --> A3["加载模型组件\nVAE + T5 TextEncoder + DiT Transformer"]
        A3 --> A4["冻结基座模型\nvae.requires_grad=False\ntext_encoder.requires_grad=False\ntransformer.requires_grad=False"]
        A4 --> A5["创建 LoRA 网络\nrank=128, alpha=128\n目标模块: k,v,q,o,ffn.0,ffn.2"]
        A5 --> A6["将 LoRA 注入 Transformer\n替换 forward 方法"]
    end

    subgraph DATA["2. 数据准备阶段"]
        B1["ImageVideoDataset\n加载 train_data.json"] --> B2["对每个样本:\n1. decord 读取视频帧\n2. resize_frame(短边→1024)\n3. 前4帧替换为 I_mix\n4. cv2.resize(1280×720)"]
        B2 --> B3["AspectRatioBatchImageVideoSampler\n按宽高比分配到 Bucket"]
        B3 --> B4["collate_fn\n1. 计算 bucket 目标尺寸\n2. Resize+CenterCrop\n3. Normalize(0.5, 0.5)\n4. 构造 mask (首帧保留/后续帧生成)"]
    end

    subgraph TRAIN["3. 训练循环 (每个 step)"]
        C1["VAE Encode\npixel → latent\n(81帧, H, W, 3) → (48ch, 21步, H/16, W/16)"] --> C2["Flow Matching\n添加噪声: z_t = (1-σ)z_0 + σ·ε"]
        C2 --> C3["DiT Transformer Forward\n预测噪声 ε_θ(z_t, t, text_embeds)"]
        C3 --> C4["Custom MSE Loss\nL = weighted_mse(ε_θ, ε_true)\n+ 可选 motion_sub_loss"]
        C4 --> C5["Backward + Gradient Clip\n+ Optimizer Step"]
    end

    subgraph VAL["4. 验证与保存"]
        D1{"global_step %\nvalidation_steps == 0?"} -->|"是"| D2["log_validation\n加载 LoRA → 推理 → 保存样本视频"]
        D1 -->|"否"| D3{"global_step %\ncheckpointing_steps == 0?"}
        D3 -->|"是"| D4["保存 LoRA 权重\ncheckpoint-{step}.safetensors"]
        D3 -->|"否"| D5["继续训练"]
    end

    INIT --> DATA
    DATA --> TRAIN
    TRAIN --> VAL
    VAL -->|"未达 max_train_steps"| TRAIN
    VAL -->|"达到 max_train_steps"| END["✅ 训练结束"]

    style INIT fill:#e3f2fd
    style DATA fill:#fff3cd
    style TRAIN fill:#d4edda
    style VAL fill:#f3e5f5
```

### 3.1 各阶段输入输出

| 阶段 | 输入 | 输出 |
|------|------|------|
| **初始化** | YAML 配置 + 预训练权重路径 | 加载好的模型组件 + 注入 LoRA 的 Transformer |
| **数据准备** | `train_data.json` + 视频文件 + 拼合首帧图像 | 经过 resize/normalize 的 batch: `pixel_values [B, 81, 3, H_b, W_b]` + `text` + `mask` |
| **VAE 编码** | `pixel_values [B, 3, 81, H_b, W_b]` | `latents [B, 48, 21, H_b/16, W_b/16]` |
| **扩散训练** | `latents` + `text_embeds` + `timesteps` | `loss` (标量) |
| **验证** | 验证 prompt + 验证图像 | 生成的样本视频 (.mp4) |
| **保存** | LoRA 网络 state_dict | `checkpoint-{step}.safetensors` |

---

## 4. 数据加载与处理详解

### 4.1 训练数据集的格式

训练数据由两部分组成：
- **`train_data.json`**: 元数据文件，JSON 数组
- **视频文件 + 拼合首帧图像**: 存放在 `train_data_dir` 目录下

```json
[
  {
    "file_path": "videos/11.mp4",
    "text": "ad23r2 the camera view suddenly changes. A fascinating demonstration...",
    "type": "video",
    "image_path": "/path/to/combined_images/video_11_combined.png"
  }
]
```

### 4.2 ImageVideoDataset 的处理流程

以下是 `dataset_transition.py` 中 `ImageVideoDataset.get_batch()` 的完整处理链路：

```python
# ====== Step 1: 读取视频 ======
with VideoReader_contextmanager(video_dir) as video_reader:
    batch_index = np.linspace(0, clip_length-1, 81, dtype=int)
    pixel_values = video_reader.get_batch(batch_index)  # (81, H, W, 3)

# ====== Step 2: 读取参考图像 ======
ref_image = Image.open(data_info['image_path']).convert('RGB')
ref_image = np.array(ref_image)

# ====== Step 3: 逐帧处理 ======
larger_side = max(min(1024), min(1024))  # = 1024

for i in range(81):
    frame = pixel_values[i]                              # 例如 (480, 832, 3)
    
    # 3a. resize_frame: 短边缩放到 larger_side
    #     如果短边 < 1024 → 不做任何操作（返回原帧）
    #     如果短边 > 1024 → 等比缩放到短边=1024
    resized_frame = resize_frame(frame, 1024)            # → (480, 832, 3) 不变
    
    # 3b. 前 4 帧替换为参考图像 (关键！)
    if i < 4:
        resized_frame = ref_image                        # I_mix 拼合首帧
    
    # 3c. 强制 resize 到 (width=1280, height=720)
    resized_frame = cv2.resize(resized_frame, (1280, 720))  # → (720, 1280, 3)

pixel_values = np.array(resized_frames)  # (81, 720, 1280, 3)
```

```mermaid
flowchart LR
    subgraph "视频原始帧 (81帧)"
        F0["帧0"] --> F1["帧1"] --> F2["帧2"] --> F3["帧3"] --> F4["帧4"] --> F5["..."] --> F80["帧80"]
    end
    
    subgraph "处理后 (81帧)"
        R0["帧0 = I_mix 参考图"] --> R1["帧1 = I_mix 参考图"]
        R1 --> R2["帧2 = I_mix 参考图"]
        R2 --> R3["帧3 = I_mix 参考图"]
        R3 --> R4["帧4 = 原始视频帧4"]
        R4 --> R5["..."] --> R80["帧80 = 原始视频帧80"]
    end
    
    F0 -.->|"替换"| R0
    F1 -.->|"替换"| R1
    F2 -.->|"替换"| R2
    F3 -.->|"替换"| R3
    F4 -.->|"保留"| R4
    F80 -.->|"保留"| R80
```

> **为什么前 4 帧要被替换为 I_mix？** 这与 Wan2.2 VAE 的时间压缩比=4 直接相关。VAE 将每 4 帧压缩为 1 个 latent 时间步。让模型看到"前 4 帧=拼贴首帧 → 后续帧=正常视频"，就是在教模型"从拼贴首帧过渡到正常视频"的行为。

### 4.3 collate_fn 中的二次处理

在 `train_lora_transition.py` 的 `collate_fn()` 中（约第 1184 行），数据会经历第二次 transform：

```python
# ====== Bucket resize ======
# 1. 计算 batch 内视频的宽高比，找到最近的 bucket
closest_size, closest_ratio = get_closest_ratio(h, w, ratios=aspect_ratio_sample_size)
# 例如: (720, 1280) → ratio=1.78 → closest_ratio="1.75" → closest_size=[672, 384] (按512基准)

# 2. 按比例缩放
if closest_size[0] / h > closest_size[1] / w:
    resize_size = closest_size[0], int(w * closest_size[0] / h)
else:
    resize_size = int(h * closest_size[1] / w), closest_size[1]

# 3. Resize + CenterCrop + Normalize
transform = transforms.Compose([
    transforms.Resize(resize_size),
    transforms.CenterCrop(closest_size),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
```

> **注意**: 当启用 `--random_hw_adapt` 和 `--training_with_video_token_length` 时，bucket 目标尺寸还会乘以 `random_downsample_ratio`（0.75~3 之间随机采样），使实际训练分辨率动态变化。

---

## 5. Bucket 采样机制详解

### 5.1 什么是 Bucket？为什么需要它？

**问题背景**：视频生成模型的 DiT Transformer 要求同一 batch 内所有样本的 latent 尺寸（H×W×T）完全一致。但如果训练数据中的视频宽高比各不相同（16:9横屏、1:1方形、9:16竖屏...），直接 resize 到同一尺寸会导致严重变形。

**Bucket 解决方案**：
- 预定义一组标准宽高比的"桶"（buckets）
- 将每个视频按宽高比分配到最接近的桶
- 同一桶内的视频具有相同/相近的宽高比
- 当某个桶积累了 batch_size 个样本时，作为一个 batch 输出

```mermaid
flowchart TD
    subgraph "输入视频 (不同宽高比)"
        V1["视频1\n480×480\nratio=1.0"]
        V2["视频2\n832×480\nratio=1.73"]
        V3["视频3\n856×480\nratio=1.78"]
        V4["视频4\n480×856\nratio=0.56"]
        V5["视频5\n960×540\nratio=1.78"]
        V6["视频6\n640×480\nratio=1.33"]
    end

    subgraph "Bucket 分组"
        B1["Bucket '1.0'\n[512×512]\n→ 视频1 ✓"]
        B2["Bucket '1.75'\n[672×384]\n→ 视频2 ✓"]
        B3["Bucket '1.78'\n[912×512]\n→ 视频3 ✓, 视频5 ✓"]
        B4["Bucket '0.57'\n[384×672]\n→ 视频4 ✓"]
        B5["Bucket '1.29'\n[576×448]\n→ 视频6 ✓"]
    end

    V1 --> B1
    V2 --> B2
    V3 --> B3
    V5 --> B3
    V4 --> B4
    V6 --> B5

    B3 -->|"攒够 batch_size=4 个? 不够"| WAIT["等待更多样本..."]
    B1 -->|"攒够 4 个? 不够"| WAIT

    style B3 fill:#d4edda
```

### 5.2 Bucket 在代码中的实现

关键代码路径：`bucket_sampler.py` → `AspectRatioBatchImageVideoSampler`

```python
# 预定义的 bucket 宽高比（以 512 为基准）
ASPECT_RATIO_512 = {
    '0.57': [384.0, 672.0],   # 竖屏 ~9:16
    '1.0':  [512.0, 512.0],   # 正方形 1:1
    '1.29': [576.0, 448.0],   # 4:3 横屏
    '1.75': [672.0, 384.0],   # 16:9 横屏
    '1.78': [912.0, 512.0],   # 16:9 横屏 (较大)
    # ... 共 33 个 bucket
}

# 采样逻辑
for idx in sampler:
    # 1. 用 cv2.VideoCapture 读取视频实际宽高
    cap = cv2.VideoCapture(video_dir)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ratio = height / width
    
    # 2. 找到最近的宽高比 bucket
    closest_ratio = min(aspect_ratios.keys(), 
                        key=lambda r: abs(float(r) - ratio))
    
    # 3. 放入对应 bucket
    bucket = self.bucket['video'][closest_ratio]
    bucket.append(idx)
    
    # 4. 攒够 batch_size 就 yield
    if len(bucket) == self.batch_size:
        yield bucket[:]
        del bucket[:]
```

### 5.3 训练时的实际 Bucket 尺寸

训练代码中会根据 `--video_sample_size` (1024) 缩放 bucket：

```python
# 在 collate_fn 开始时
aspect_ratio_sample_size = {
    key: [x / 512 * video_sample_size / random_downsample_ratio 
          for x in ASPECT_RATIO_512[key]] 
    for key in ASPECT_RATIO_512.keys()
}
```

例如，`video_sample_size=1024, ratio=1`：
- Bucket '1.75' = [672×2, 384×2] = **[1344, 768]** → 这与 FFGO 论文的训练分辨率完全一致！
- Bucket '1.78' = [912×2, 512×2] = **[1824, 1024]**

当启用 `--random_hw_adapt` 时，`random_downsample_ratio` 在 0.75~3 之间随机采样，实际训练分辨率在约 **224×384** 到 **1344×768** 之间动态变化。

> **关键理解**：你的训练参数 `--height=720 --width=1280` 控制的是 **cv2.resize 的中间目标尺寸**。之后 bucket 采样器会根据视频的实际宽高比再做一次 resize+centercrop，这才是最终送入 VAE 的分辨率。

---

## 6. 模型架构与 LoRA 注入

### 6.1 Wan2.2-TI2V-5B 模型架构

```mermaid
graph TB
    subgraph "文本编码"
        PROMPT["Text Prompt\n'ad23r2 the camera...'"] --> TOKEN["T5 Tokenizer\numt5-xxl, vocab=256384"]
        TOKEN --> T5["T5 Text Encoder\n24 layers, dim=4096, 64 heads"]
        T5 --> TEXT_EMB["Text Embeddings\n[seq_len, 4096]"]
    end

    subgraph "图像/视频编码"
        VIDEO["Video Frames\n[B, 3, 81, H, W]"] --> VAE_ENC["VAE Encoder\nAutoencoderKLWan3_8\n时间压缩=4, 空间压缩=16"]
        VAE_ENC --> LATENT["Latent\n[B, 48, 21, H/16, W/16]"]
        
        IMAGE["Reference Image\nI_mix (拼合首帧)"] --> VAE_ENC_IMG["VAE Encoder\n(同上)"]
        VAE_ENC_IMG --> IMG_LATENT["Image Latent\n条件注入"]
    end

    subgraph "去噪 Transformer"
        LATENT --> NOISE["+ 噪声 ε\nFlow Matching"]
        NOISE --> DIT["Wan2_2Transformer3DModel\nDiT (Diffusion Transformer)\n~5B params, 单Transformer"]
        TEXT_EMB --> DIT
        IMG_LATENT --> DIT
        DIT --> PRED["预测噪声 ε_θ"]
    end

    subgraph "解码"
        PRED --> DENOISE["去噪迭代\nFlowMatchEulerDiscreteScheduler\nshift=5.0, 1000 steps"]
        DENOISE --> VAE_DEC["VAE Decoder"]
        VAE_DEC --> OUTPUT["生成视频\n[B, 3, 81, H×16, W×16]"]
    end

    style DIT fill:#ffd93d
```

**关键架构参数（来自 `wan_civitai_5b.yaml`）**：

| 组件 | 参数 | 说明 |
|------|------|------|
| VAE 类型 | `AutoencoderKLWan3_8` | TI2V 5B 专用 VAE |
| 时间压缩比 | 4 | 4 帧 → 1 latent 步 |
| 空间压缩比 | **16** | H/16, W/16 |
| Latent 通道 | 48 | |
| T5 编码器 | umt5-xxl | dim=4096, 24 layers |
| 文本长度 | 512 tokens | |
| 调度器 | FlowMatchEulerDiscrete | shift=5.0, 1000 训练步 |
| Transformer 类型 | **single** | 非 MoE（5B 只有一个 Transformer） |

### 6.2 LoRA 注入机制

**LoRA 的数学原理**：

对于原始权重矩阵 $W \in \mathbb{R}^{d \times k}$，LoRA 学习低秩分解：

$$W' = W + \Delta W = W + \alpha \cdot A \cdot B$$

其中 $A \in \mathbb{R}^{d \times r}$, $B \in \mathbb{R}^{r \times k}$, $r=128$（rank）。

**前向传播**：

$$h = Wx + \frac{\alpha}{r} \cdot A(Bx)$$

```python
class LoRAModule(torch.nn.Module):
    def forward(self, x):
        # 原始模块的前向
        org_forwarded = self.org_forward(x)  # Wx
        
        # LoRA 支路
        lx = self.lora_down(x)   # Bx: (in_dim → rank)
        lx = self.lora_up(lx)    # A(lx): (rank → out_dim)
        
        # 合并: h = Wx + (α/r) * A(Bx)
        return org_forwarded + lx * self.multiplier * self.scale
        #                               multiplier=1.0, scale=α/r=128/128=1
```

**注入的目标模块**（在 `train_lora_transition.py` 第 82 行定义）：

```python
LORA_MODULES = ["k", "v", "q", "o", "ffn.0", "ffn.2"]
```

| 模块 | 所属层 | 作用 |
|------|--------|------|
| **q** | Self-Attention / Cross-Attention | Query 投影 |
| **k** | Self-Attention / Cross-Attention | Key 投影 |
| **v** | Self-Attention / Cross-Attention | Value 投影 |
| **o** | Self-Attention / Cross-Attention | Output 投影 |
| **ffn.0** | Feed-Forward Network | 第一层线性变换 |
| **ffn.2** | Feed-Forward Network | 第二层线性变换 |

> **注意**：你的训练使用 `--boundary_type=full`（单 Transformer），所以只有一个 LoRA 网络。FFGO 论文的 14B MoE 模型有两个 Transformer，每个需要单独训练一个 LoRA。

**LoRA 参数量估算**：

对于 TI2V 5B 模型，rank=128，注入 6 个模块类型：
- 每个 attention 层约 30-40 层 × 6 个模块
- 每个 LoRA 模块参数量 ≈ (d_in + d_out) × 128
- 估算总 LoRA 参数量约在 **几十 MB 级别**（相对 5B 基座模型非常小）

---

## 7. 训练循环与 Loss 计算

### 7.1 Flow Matching 训练

FFGO 使用 **Flow Matching** 而非传统的 DDPM 扩散：

```python
# ====== Step 1: VAE 编码 ======
latents = vae.encode(pixel_values).sample()  
# [B, 3, 81, H, W] → [B, 48, 21, H/16, W/16]

# ====== Step 2: 采样噪声 ======
noise = torch.randn_like(latents)

# ====== Step 3: 采样时间步 ======
# uniform_sampling=True: 均匀采样 [0, 1000)
indices = idx_sampling(batch_size, generator=generator)
timesteps = noise_scheduler.timesteps[indices]  # 离散时间步索引

# ====== Step 4: Flow Matching 加噪 ======
sigmas = get_sigmas(timesteps)
noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
# z_t = (1-σ)·z_0 + σ·ε

# ====== Step 5: 目标 ======
target = noise - latents  # v-prediction (速度预测)
```

**Flow Matching 的核心思想**：在干净数据 $z_0$ 和纯噪声 $\varepsilon$ 之间建立线性插值路径 $z_t = (1-t)z_0 + t\varepsilon$，模型学习预测速度场 $v(z_t, t) = \varepsilon - z_0$。

### 7.2 TI2V 特殊处理

TI2V 模式下，模型接收图像条件来控制视频生成：

```python
# ====== TI2V 模式下的 mask 处理 ======
if args.train_mode == "ti2v":
    # mask: 首帧保留（mask=0），后续帧重新生成（mask=1）
    # mask 形状: [B, 1, 81, H, W]
    
    # 前 4 帧的 mask 被重复 4 次（匹配 VAE 时间压缩）
    mask = torch.concat([
        torch.repeat_interleave(mask[:, :, 0:1], repeats=4, dim=2), 
        mask[:, :, 1:]
    ], dim=2)
    
    # 50% 概率: t2v 模式（全图生成）
    # 50% 概率: ti2v 模式（首帧条件+后续生成）
    if t2v_in_ti2v:  # 50% 概率
        # 用 mask 条件控制：mask=1 区域用噪声填充
        noisy_latents = (1 - mask) * inpaint_latents + mask * noisy_latents
        # 对 mask=1 区域的时间步设为大值
        timesteps = mask[:, 0, :, ::2, ::2] * timesteps...
    else:
        timesteps = mask.new_ones(bs, seq_len) * timesteps
```

### 7.3 Loss 函数深度讲解

#### 7.3.1 数据维度全景

在理解 Loss 之前，先搞清楚数据的维度：

```python
# ====== 训练时的数据流 ======

# 视频帧 (pixel space)
pixel_values:  [B, 3, 81, H, W]     # B=batch_size=4, H/W 由 bucket 决定
#               ↑  ↑  ↑   ↑   ↑
#               │  │  │   │   └── 宽度 (如 768)
#               │  │  │   └── 高度 (如 1344)  
#               │  │  └── 帧数 (81帧)
#               │  └── RGB 3通道
#               └── batch 中的样本数

# VAE 编码后 (latent space)
latents:       [B, 48, 21, H/16, W/16]
#               ↑  ↑   ↑   ↑      ↑
#               │  │   │   │      └── 空间压缩 16× (768/16=48)
#               │  │   │   └── 空间压缩 16× (1344/16=84)
#               │  │   └── 时间压缩 4× ((81-1)/4+1=21)
#               │  └── VAE latent 通道数
#               └── batch size

# DiT 预测输出 (与 latents 同形状)
noise_pred:    [B, 48, 21, H/16, W/16]
target:        [B, 48, 21, H/16, W/16]  # = noise - latents (Flow Matching 目标)
```

#### 7.3.2 Loss 计算：对所有维度做 MSE 平均

**是的，所有 81 帧都参与计算，所有空间位置也都参与，然后取平均。**

```python
def custom_mse_loss(noise_pred, target, weighting=None, threshold=50):
    """
    输入:
      noise_pred: [B, C, T, H, W]  预测的速度场
      target:     [B, C, T, H, W]  真实速度场 (= noise - latents)
      weighting:  [B, 1, 1, 1, 1]  每个样本的时间步权重 (broadcast)
    
    输出:
      loss: 标量 (scalar)
    """
    # Step 1: 逐元素差值
    diff = noise_pred - target
    # diff: [B, C, T, H, W], 每个位置都是 预测值 - 真实值
    
    # Step 2: 逐元素 MSE (reduction='none' 表示不求和)
    mse_loss = F.mse_loss(noise_pred, target, reduction='none')
    # mse_loss: [B, C, T, H, W], 每个元素 = (pred - target)²
    
    # Step 3: 离群值过滤
    # 如果 |diff| > 50, 说明这个位置的预测偏差太大
    # 可能是异常值, 将其 mask 掉 (不参与平均)
    mask = (diff.abs() <= threshold).float()
    # mask: [B, C, T, H, W], 每个位置 = 0 或 1
    masked_loss = mse_loss * mask
    # 被 mask 的位置 loss 变为 0
    
    # Step 4: 应用时间步权重
    if weighting is not None:
        # weighting: [B, 1, 1, 1, 1] → broadcast 到 [B, C, T, H, W]
        masked_loss = masked_loss * weighting
    
    # Step 5: 全局平均
    # .mean() 对所有维度求平均 → 得到一个标量
    return masked_loss.mean()
```

#### 7.3.3 可视化：一个 Loss 值包含了什么

```
一个 batch 的 loss 标量 = 
  mean(
    样本1 的所有帧的所有像素的 weighted_mse +
    样本2 的所有帧的所有像素的 weighted_mse +
    样本3 的所有帧的所有像素的 weighted_mse +
    样本4 的所有帧的所有像素的 weighted_mse
  )

具体到每个样本:
  样本1 贡献 = mean(
    帧0: 48通道 × (H/16)×(W/16) 个 latent 像素的 mse,
    帧1: 同上,
    ...
    帧20: 同上  (21个 latent 时间步, 对应81帧像素)
  )
  
总共涉及的元素数量:
  B × C × T × H_latent × W_latent
  = 4 × 48 × 21 × (1344/16) × (768/16)   ← 以 bucket [1344,768] 为例
  = 4 × 48 × 21 × 84 × 48
  ≈ 16.3 百万个元素
  → 全部取平均 → 1 个 loss 标量
```

#### 7.3.4 反向传播：梯度如何流动

这是很多人困惑的地方，下面是完整的梯度流：

```mermaid
flowchart TD
    L["loss (标量)\n一个数值, 如 0.0234"] -->|".backward()"| G1["∂loss/∂noise_pred\n[B, C, T, H, W]\n每个 latent 像素都有梯度"]

    G1 -->|"链式法则"| G2["∂loss/∂(DiT 输出)\nDiT 最后一层的梯度"]

    G2 -->|"反向穿过"| G3["DiT Transformer 各层\nSelf-Attention, Cross-Attention, FFN\n每层都计算梯度"]

    G3 -->|"到达 LoRA 层"| G4["∂loss/∂(LoRA_A)\n∂loss/∂(LoRA_B)\n只有这两个矩阵有梯度!"]

    G4 -->|"基座权重冻结"| G5["基座 W: requires_grad=False\n→ 梯度被阻断, 不更新"]

    G4 -->|"Optimizer.step()"| G6["更新 LoRA_A 和 LoRA_B\nW' = W + α·A·B\n(只有 A和B 变了, W 不变)"]

    style L fill:#ff6b6b,color:#fff
    style G4 fill:#d4edda
    style G5 fill:#e0e0e0
```

**关键理解**：
- Loss 是一个标量，但它包含了所有帧、所有空间位置的平均信息
- `.backward()` 时，梯度从 loss 标量反向传播到每个 latent 像素，再穿过 DiT 的所有层
- 基座模型的权重（W）被冻结（`requires_grad=False`），梯度在它们上面被阻断
- 只有 LoRA 的 A 和 B 矩阵接收梯度并更新
- 下一次 forward 时，虽然 W 没变，但 A 和 B 变了，所以 ΔW 变了，输出也变了

#### 7.3.5 离群值过滤 (threshold=50) 的作用

```python
mask = (diff.abs() <= threshold).float()  # threshold=50
masked_loss = mse_loss * mask
```

**为什么需要过滤离群值？**

在 Flow Matching 训练中，某些 (帧, 空间位置) 的预测误差可能极大（几百甚至上千）。这些离群值如果参与平均，会主导梯度方向，导致训练不稳定。

```
举例:
  位置A: diff=2.0   → mse=4.0    → 保留 ✓ (|diff| ≤ 50)
  位置B: diff=0.5   → mse=0.25   → 保留 ✓
  位置C: diff=200.0 → mse=40000  → 丢弃 ✗ (|diff| > 50)
  
  如果不过滤: mean = (4.0 + 0.25 + 40000) / 3 ≈ 13335
              → 梯度完全被位置C主导, 其他位置学不到东西
  
  过滤后:     mean = (4.0 + 0.25) / 2 = 2.125
              → 梯度反映大多数位置的实际情况
```

#### 7.3.6 时间步权重 (weighting) 的作用

```python
weighting = compute_loss_weighting_for_sd3(
    weighting_scheme="none",  # 你的配置
    sigmas=sigmas
)
```

不同的 `weighting_scheme` 会给不同噪声水平的时间步赋予不同权重：

| weighting_scheme | 含义 | 效果 |
|-----------------|------|------|
| `"none"` | 所有权重=1，均匀对待 | 所有时间步贡献相同（你的配置） |
| `"sigma_sqrt"` | 权重 ∝ 1/√σ | 低噪声步（细节）权重大 |
| `"logit_normal"` | 权重按 logit-normal 分布 | 中间噪声步权重大 |
| `"cosmap"` | 权重按 cosine map | 类似 cosmap 分布 |

你的训练用的是 `"none"`，所以实际上 weight=1，没有特殊加权。flow matching 公式本身已经通过 sigmas 隐式地给了不同时间步不同的信号强度。

#### 7.3.7 Flow Matching Loss 的物理含义

回顾 Flow Matching 的设定：

```
z_t = (1-σ)·z_0 + σ·ε        (加噪)
target = ε - z_0              (速度场 = 噪声 - 干净数据)
noise_pred = v_θ(z_t, t, c)   (模型预测的速度场)

loss = MSE(v_θ, ε - z_0)      (预测速度与真实速度的均方误差)
```

**直觉理解**：
- 在 σ≈0（几乎无噪声）：模型应该预测 ε - z_0 ≈ -z_0（因为 ε 很小），即"保持原样"
- 在 σ≈1（全是噪声）：模型应该预测 ε - z_0 ≈ ε（因为 z_0 被噪声覆盖），即"指向纯噪声方向"
- 在 σ≈0.5（中等噪声）：模型需要预测中间状态的速度

**Loss 下降意味着**：模型越来越准确地预测"在当前噪声水平下，latent 应该往哪个方向变化、变化多快"。

### 7.4 优化器与学习率

```python
# 优化器: AdamW
optimizer = AdamW(
    trainable_params_optim,
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=3e-2,
    eps=1e-10,
)

# LoRA 参数的学习率分组
trainable_params_optim = network.prepare_optimizer_params(
    text_encoder_lr=lr/2,   # 1e-4 / 2 = 5e-5 (代码中实际未使用)
    unet_lr=lr,             # 1e-4
    default_lr=lr           # 1e-4
)
```

---

## 8. 验证与 Checkpoint 保存

### 8.1 验证机制

训练过程中定期（每 `validation_steps` 步）运行验证推理：

```python
def log_validation(vae, text_encoder, tokenizer, transformer3d, network, ...):
    # 1. 创建临时 Pipeline（加载当前 LoRA 权重）
    pipeline = Wan2_2TI2VPipeline(...)
    pipeline = merge_lora(pipeline, None, 1, device, 
                          state_dict=network.state_dict(), 
                          transformer_only=True)
    
    # 2. 用验证 prompt + 验证图像做推理
    input_video, input_video_mask, _ = get_image_to_video_latent(
        validation_image, None, 
        video_length=81, sample_size=[h, w]
    )
    sample = pipeline(
        validation_prompt,
        num_frames=81,
        height=h, width=w,
        guidance_scale=6.0,
        video=input_video,
        mask_video=input_video_mask,
    ).videos
    
    # 3. 保存样本
    save_videos_grid(sample, f"sample/sample-{global_step}-{i}.mp4")
```

**你的训练配置中的验证设置**（来自 `train_lora_transition.sh`）：
- `validation_steps=50`
- 3 个验证 prompt + 3 个验证图像
- 每 50 步生成 3 个验证视频

### 8.2 Checkpoint 保存策略

```python
# 保存频率
checkpointing_steps = 50  # 每 50 步保存一次

# 保存内容：仅 LoRA 权重（.safetensors 格式）
def save_model(ckpt_file, unwrapped_nw):
    unwrapped_nw.save_weights(ckpt_file, weight_dtype, None)

# 文件命名: checkpoint-{global_step}.safetensors
# 例如: checkpoint-50.safetensors, checkpoint-100.safetensors, ...

# 可选: 限制 checkpoint 数量
if args.checkpoints_total_limit is not None:
    # 超出限制时删除最旧的 checkpoint
```

### 8.3 训练结束条件

训练结束由 `--num_train_epochs` 和 `--max_train_steps` 共同控制：

```python
# 如果指定了 max_train_steps，覆盖 epochs
if args.max_train_steps is None:
    args.max_train_steps = args.num_train_epochs * num_update_steps_per_epoch

# 你的配置: epochs=82（来自 configs/train_ffgo.yaml）
# 43个样本, batch_size=4 → 每 epoch 约 11 步
# 总步数 ≈ 82 × 11 = ~900 步
```

---

## 9. 分辨率与帧长：代码做了什么、你还需要做什么

### 9.1 训练代码已经自动处理的

| 方面 | 代码做了什么 | 你不需要做的 |
|------|-------------|-------------|
| **帧数统一** | 所有视频统一采样 81 帧（`np.linspace(0, clip_len-1, 81)`） | 不需要手动裁剪到 81 帧 |
| **帧数不足** | `min_sample_n_frames = min(81, video_frames)` → 自动适应 | 但视频太短 (<81) 会导致训练效果变差 |
| **分辨率 resize** | `cv2.resize(1280, 720)` + bucket resize + CenterCrop | 不需要手动 resize |
| **宽高比分组** | Bucket 采样自动将相近宽高比的视频分到同一 batch | 不需要手动分组 |
| **Normalize** | 自动 `Normalize(mean=0.5, std=0.5)` | 不需要预处理 |

### 9.2 你仍然需要做的

| 方面 | 为什么需要 | 建议 |
|------|----------|------|
| **收集 ≥81 帧的视频** | 代码只能从已有帧中采样，不能无中生有。如果视频只有 30 帧，训练效果会差 | 收集时长 ≥5s 的视频（24fps下=120帧），留裁剪余量 |
| **避免极端宽高比** | 竖屏 256×480 被拉伸到 1280×720 会严重变形 | 收集 16:9 或接近的视频（1920×1080, 1280×720, 960×540） |
| **避免低分辨率** | 低分辨率视频上采样后模糊，训练信号弱 | 原始短边 ≥480px，最好 ≥720px |
| **统一帧率** | 不同帧率意味着不同的运动速度 | 统一用 24fps 或 30fps |
| **前 4 帧替换由代码完成** | 你已经提供了 I_mix 拼合首帧（image_path），代码会自动替换 | 确保 I_mix 图像质量好、布局正确 |

### 9.3 数据处理链路总结

```mermaid
flowchart TD
    subgraph "你需要准备的"
        A["原始视频\n≥81帧, 16:9, ≥480P"]
        B["拼合首帧 I_mix\n(元素左+背景右)"]
        C["train_data.json\n(file_path, text, image_path)"]
    end

    subgraph "训练代码自动处理"
        D["decord 读取视频帧"]
        E["resize_frame (短边→1024)"]
        F["前4帧替换为 I_mix"]
        G["cv2.resize (1280×720)"]
        H["Bucket 宽高比分组"]
        I["collate_fn: Resize+CenterCrop+Normalize"]
        J["VAE Encode → DiT 训练"]
    end

    A --> D
    B --> F
    C --> D
    D --> E --> F --> G --> H --> I --> J
```

**一句话总结**：代码会帮你做 resize、帧数采样、normalize、前4帧替换。你只需要提供**高质量**的原始视频（≥81帧、16:9、≥480P）和拼合首帧，不需要自己做预处理。

### 9.4 两次 Resize 深度解析：为什么不能一次到位？

你可能会困惑：为什么 ImageVideoDataset 里已经 `cv2.resize(1280, 720)` 了一次，到了 collate_fn 又做一次 Bucket Resize？

**答案是：这两次 Resize 发生在不同的阶段、服务于不同目的、且互相独立。我先修正上一版的错误解释，然后给出正确分析。**

#### 9.4.1 先纠正上一版的误导

上一版我用这个例子来说明第一次 resize 的必要性：

> "batch 中有两个视频: 视频A 原始 256×480 (竖屏), 视频B 原始 1920×1080 (横屏)。如果没有第一次 resize，bucket 无法有效分组..."

**这个例子是错的。** 256×480 (ratio=1.875) 和 1920×1080 (ratio=0.56) 宽高比天差地别，**Bucket 采样器本来就会把它们分到不同的桶**（前者进 '1.75' 桶，后者进 '0.57' 桶），它们永远不会出现在同一个 batch 中。第一次 resize 的目的**不是**把不同宽高比的视频强行塞到一起。

#### 9.4.2 正确理解：两次 Resize 各司其职

```mermaid
flowchart TD
    subgraph STAGE1["阶段1: dataset_transition.py → get_batch()"]
        S1A["目的: 为每个样本创建统一的中间表示"]
        S1B["做了什么:\n1. resize_frame(): 如果短边>1024则缩小\n2. 前4帧替换为 I_mix 参考图\n3. cv2.resize(1280,720): 强制统一画布"]
        S1C["输入: 单个视频 (任意原始分辨率)\n输出: numpy (81, 720, 1280, 3)"]
    end

    subgraph STAGE2["阶段2: bucket_sampler.py (独立运行)"]
        S2A["目的: 按宽高比将样本分组"]
        S2B["做了什么:\n用 cv2.VideoCapture 读磁盘文件的原始宽高\n→ 计算原始 ratio\n→ 分配到最接近的 bucket"]
        S2C["注意: 它读的是原始视频文件!\n不是阶段1 resize后的数据!\n两个阶段是独立的!"]
    end

    subgraph STAGE3["阶段3: collate_fn → Bucket Resize"]
        S3A["目的: 将1280×720中间表示适配到bucket尺寸"]
        S3B["做了什么:\n基于当前帧(1280×720)的宽高比\n→ 选最近bucket\n→ Resize+CenterCrop\n→ Normalize"]
        S3C["输入: 同bucket的4个样本 (都是1280×720)\n输出: tensor [4, 81, 3, H_b, W_b]"]
    end

    STAGE1 --> STAGE3
    STAGE2 --> STAGE3

    style STAGE1 fill:#e3f2fd
    style STAGE2 fill:#f3e5f5
    style STAGE3 fill:#fff3cd
```

**两个独立的决策链**：

```
链1 (数据加载):   get_batch → cv2.resize(1280,720) → 返回 numpy
链2 (bucket分组): bucket_sampler → 读取原始视频宽高 → 分桶

两个链在 collate_fn 汇合:
  collate_fn 收到: 
    - 来自链1的: 已经resize成1280×720的帧数据
    - 来自链2的: 同bucket的样本索引 (保证这些样本原始宽高比相似)
  collate_fn 做: bucket resize (基于1280×720帧的当前尺寸)
```

#### 9.4.3 第一次 Resize 的真正目的

第一次 `cv2.resize(1280, 720)` 的目的是**为后续处理提供一个统一的输入格式**。具体来说：

**目的 1：参考图像 (I_mix) 的插入需要统一的画布**

前 4 帧要被替换为 I_mix 拼合首帧。I_mix 本身是一个固定尺寸的图像（你的 combined_images 都是某个固定分辨率）。如果不先把视频帧统一到一个标准画布，I_mix 就需要根据每段视频的不同分辨率动态缩放，代码会非常复杂。

```python
# dataset_transition.py 第 491-496 行
if i < 4:
    resized_frame = ref_image  # I_mix 替换前4帧
resized_frame = cv2.resize(resized_frame, (self.width, self.height))  # 统一到1280×720
# ↑ 这两步放在一起：先替换，再统一resize。I_mix和视频帧进入同一个"坐标系"
```

**目的 2：让 collate_fn 的输入尺寸可预测**

collate_fn 需要基于帧的尺寸来选择 bucket。如果每个样本的帧尺寸不同（有的 256×480，有的 1920×1080），collate_fn 无法在一个 batch 内做统一的 Resize+CenterCrop。先统一到 1280×720，collate_fn 就知道每个样本的输入都是 720×1280，可以统一处理。

**目的 3：提供一个比最终训练分辨率略大的"富余画布"**

1280×720 比典型的训练分辨率（通过 bucket 得到，如 1344×768 或更小）大一些或相近。从较大的画布做 CenterCrop+Resize 到目标尺寸，比从小画布上采样要好——至少不会丢失原始视频中的细节。

#### 9.4.4 第二次 Resize 的真正目的

第二次 Resize（collate_fn 中的 Bucket Resize）的目的是**将 1280×720 的中间表示适配到模型实际需要的训练分辨率**。

关键代码（collate_fn 中，约第 1250-1326 行）：

```python
# Step 1: 根据当前帧尺寸 (720, 1280) 选最接近的 bucket
closest_size, closest_ratio = get_closest_ratio(
    720, 1280,                          # ← 当前帧尺寸！来自 cv2.resize
    ratios=aspect_ratio_sample_size     # ← 已缩放的 bucket 尺寸表
)
# 720/1280 = 0.5625 → 最近 bucket '0.57' → [768, 1344]

# Step 2: 等比缩放（保持宽高比）
if closest_size[0] / h > closest_size[1] / w:
    resize_size = (closest_size[0], int(w * closest_size[0] / h))
else:
    resize_size = (int(h * closest_size[1] / w), closest_size[1])

# Step 3: CenterCrop + Normalize
transform = transforms.Compose([
    transforms.Resize(resize_size),
    transforms.CenterCrop(closest_size),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
```

**注意一个关键细节**：collate_fn 用的是 **cv2.resize 之后的帧尺寸**（720, 1280）来计算 ratio，不是原始视频的宽高比。因为所有帧都已经是 1280×720 了，ratio 总是 720/1280 = 0.5625。

#### 9.4.5 关键洞察：这个设计假设所有训练视频都是横屏的

```mermaid
flowchart TD
    subgraph LANDSCAPE["横屏视频 (如 832×480, 1920×1080)"]
        L1["原始: 832×480\n宽>高 ✓"] --> L2["cv2.resize(1280,720)\n等比拉伸, 轻微变形"]
        L2 --> L3["collate_fn: ratio=0.56\n→ bucket '0.57'\n→ [768, 1344]"]
        L3 --> L4["✅ 横屏→横屏\n宽高比一致, 效果好"]
    end

    subgraph PORTRAIT["竖屏视频 (如 480×856, 256×480)"]
        P1["原始: 480×856\n宽<高 ✗"] --> P2["cv2.resize(1280,720)\n严重水平拉伸!\n竖屏内容被压扁"]
        P2 --> P3["collate_fn: ratio=0.56\n→ bucket '0.57'\n→ [768, 1344]"]
        P3 --> P4["⚠️ 竖屏→横屏→竖屏\n内容被拉伸两次\n质量严重受损"]
    end

    style LANDSCAPE fill:#d4edda
    style PORTRAIT fill:#ff6b6b,color:#fff
```

**这就是为什么你的自建数据（含大量竖屏 256×480 视频）在训练中表现不佳的又一个技术原因**——代码设计时假设训练视频都是横屏的。竖屏视频在 cv2.resize 阶段被严重水平拉伸（人物和物体被压扁），虽然 collate_fn 的 bucket resize 会把尺寸调整回竖屏比例（[768, 1344] 是竖屏），但画面内容的变形已经发生，无法完全恢复。

这也解释了为什么只有 11 个官方横屏视频训练效果反而更好——它们完美匹配代码的设计假设。

### 9.5 Bucket 缩放机制详解（`--video_sample_size` 的作用）

#### 问题：`--video_sample_size=1024` 到底是干什么的？

`video_sample_size` 是**所有 bucket 尺寸的统一缩放因子**。它控制 collate_fn 中 bucket resize 的目标分辨率范围。

Bucket 尺寸计算公式（在 collate_fn 中）：

```python
aspect_ratio_sample_size = {
    key: [x / 512 * video_sample_size / random_downsample_ratio 
          for x in ASPECT_RATIO_512[key]] 
    for key in ASPECT_RATIO_512.keys()
}
```

**为什么以 512 为基准？** 因为 ASPECT_RATIO_512 中预定义的宽高值都是以 512 为参考分辨率设计的。乘以 `video_sample_size / 512` 就可以将这些值缩放到任意目标分辨率。

#### 具体数字示例

假设 `video_sample_size=1024`, `random_downsample_ratio=1`：

```
ASPECT_RATIO_512 原始定义:
  '0.57': [384, 672]   ← 以 512 为基准的尺寸
  '1.0':  [512, 512]
  '1.75': [672, 384]

缩放因子: 1024/512 = 2

缩放后:
  '0.57': [384×2, 672×2] = [768, 1344]    ← 竖屏, h>w
  '1.0':  [512×2, 512×2] = [1024, 1024]   ← 正方形
  '1.75': [672×2, 384×2] = [1344, 768]    ← 横屏, w>h ← 论文的 1344×768!
```

**你的实际训练中**：所有视频帧经过 cv2.resize 后都是 1280×720（ratio=0.5625），collate_fn 会选 bucket '0.57' → [768, 1344]（或由 random_downsample_ratio 扰动后的近似值）。

**当 `random_downsample_ratio` 变化时**：

```
random_downsample_ratio=1:  bucket '0.57' = [768, 1344]
random_downsample_ratio=2:  bucket '0.57' = [768/2, 1344/2] = [384, 672]
random_downsample_ratio=0.75: bucket '0.57' = [768/0.75, 1344/0.75] ≈ [1024, 1792]
```

训练中每个 batch 的 `random_downsample_ratio` 都可能不同，所以模型会在多种分辨率下训练，增强泛化能力。

### 9.6 你的训练数据最终都去了哪个分辨率？

**直接回答**：

1. **所有视频帧在经过 cv2.resize 后都变成了 1280×720 像素**（这是一个中间格式）
2. **在 collate_fn 中，根据 bucket 缩放，它们会被进一步 resize**

由于你的所有视频经过 cv2.resize 后都是 1280×720（ratio=0.5625），collate_fn 会统一选择最接近的 bucket。对于 ratio=0.5625，最近的是 **bucket '0.57'**。

**在 `video_sample_size=1024, random_downsample_ratio=1` 时**：
- Bucket '0.57' = [768, 1344]
- 最终送入 VAE 的分辨率 = **768 × 1344**（这是一个竖屏尺寸！h>w）

**在 `random_downsample_ratio` 变化时**（因为 `--random_hw_adapt` 启用）：
- ratio=2 时: [384, 672]
- ratio=1 时: [768, 1344]  
- ratio=0.75 时: [1024, 1792]

**等等——768×1344 是竖屏？** 没错。注意 ASPECT_RATIO_512 的格式是 [height, width]（在 collate_fn 中被当作 closest_size = [H, W]）。'0.57' 对应 height/width=0.57，即高度小于宽度。所以 [768, 1344] 表示 H=768, W=1344，**这仍然是横屏**（宽 > 高）。

> **澄清 ASPECT_RATIO_512 的值顺序**：`{ratio: [H, W]}`，其中 ratio = H/W。所以 '0.57': [384, 672] 表示 H=384, W=672, H/W=0.57。放大 2 倍后 [768, 1344]，H=768, W=1344，宽远大于高，是标准的横屏尺寸。

**所以你的训练数据最终的送入 VAE 的分辨率范围是**：

| random_downsample_ratio | 最终分辨率 (H×W) | 说明 |
|------------------------|-----------------|------|
| 3.0 | 256 × 448 | 最小（极端缩小） |
| 2.0 | 384 × 672 | 较小 |
| 1.0 | **768 × 1344** | 基准（= 1344×768 的转置表示） |
| 0.75 | 1024 × 1792 | 最大（极端放大） |

**一句话总结**：你的所有训练数据最终都会通过 bucket 机制被 resize 到相近的分辨率范围（以 768×1344 为中心，通过 random_downsample_ratio 波动），因为 cv2.resize 已经把所有视频统一到了 1280×720 的中间格式，collate_fn 看到的所有帧 ratio 都相同。

### 9.7 为什么一定要两次 Resize？为什么不直接从原始分辨率分桶？

这是你最核心的困惑。让我用一个完整的思维实验来解释。

#### 为什么不能"直接从原始分辨率分桶"？

你提出的方案——"根据原始视频分辨率将视频分配到不同 bucket，每个 bucket 用不同的 resize 参数直接处理"——在理论上是可行的。实际上，这就是很多视频训练框架采用的策略。但 FFGO 的训练代码没有这样做，原因是**历史设计路径**：

```mermaid
flowchart TD
    subgraph IDEAL["理想方案: 直接从原始分辨率分桶"]
        I1["读视频 → 得到原始H,W"]
        I2["根据原始 ratio 选 bucket"]
        I3["直接 resize+centercrop 到 bucket 尺寸"]
        I4["前4帧替换为 I_mix"]
    end

    subgraph ACTUAL["实际方案: 两步 resize"]
        A1["读视频 → 得到原始H,W"]
        A2["cv2.resize(1280,720) ← 先统一"]
        A3["前4帧替换为 I_mix"]
        A4["collate_fn 再 bucket resize"]
    end

    IDEAL -.- NOTE["理想方案的问题:\nI_mix 是固定尺寸的图像\n不同 bucket 的帧尺寸不同\n前4帧替换时, I_mix 需要动态适配每种bucket\n→ 代码会很复杂"]
    
    ACTUAL -.- NOTE2["实际方案的权衡:\n先把所有帧+I_mix 统一到同一画布\n→ 前4帧替换逻辑简单\n→ collate_fn再统一做bucket resize\n→ 代码简洁但引入了中间步骤"]

    style IDEAL fill:#d4edda
    style ACTUAL fill:#fff3cd
```

**根本原因**：前 4 帧要被替换为 I_mix 参考图。I_mix 是一个**固定分辨率的 PNG 文件**（你提供的 `combined_images`）。如果不同视频在 `get_batch` 阶段就已经有不同的分辨率（因为去了不同的 bucket），那么插入 I_mix 时需要为每种分辨率做动态适配。先统一到 1280×720 画布上，前 4 帧替换和后续的 collate_fn 处理都变得简单。

#### 那第一次 resize 会不会让原视频变形？

**会的，但这在 FFGO 的设计中是"可接受的代价"。**

因为 FFGO 假设所有训练视频都是**横屏（landscape）**的。对于横屏视频（如原始的 832×480, 1280×720, 1920×1080），`cv2.resize(1280, 720)` 只是**等比例缩放或轻微拉伸**，变形很小：

```
横屏视频 (832×480, ratio=1.73):
  832 → 1280 (1.54×), 480 → 720 (1.50×)
  → 两个方向拉伸比例接近 (1.54 vs 1.50)
  → 画面变形轻微

横屏视频 (1920×1080, ratio=1.78):
  1920 → 1280 (0.67×), 1080 → 720 (0.67×)
  → 正好等比例缩小
  → 零变形
```

竖屏视频才是问题——但 FFGO 的训练数据中根本**没有**竖屏视频。

### 9.8 官方 11 个训练示例的实际参数

#### 重要发现：你的 `ffgo_official_training_data` 已经被你 resize 过了

**FFGO 仓库原始训练数据**（`FFGO-Video-Customization/Data/train/round2_mixed_videos_81_frames/`）：

| 参数 | 值 |
|------|-----|
| **分辨率** | **1280 × 720** |
| **帧率** | 24 fps (大部分) / 23.976 fps (2个) |
| **帧数** | **81** |
| **时长** | 3.375 秒 |
| **编码** | MPEG-4 (mpeg4) |

**你的 `ffgo_official_training_data`**（你预处理过的版本）：

| 参数 | 值 |
|------|-----|
| **分辨率** | **832 × 480** |
| **帧率** | 24 fps |
| **帧数** | 81 |
| **时长** | 3.375 秒 |
| **编码** | MPEG-4 (mpeg4) |

**对比结论**：官方的训练视频本来就是 1280×720，不是 832×480。你（或你之前的某个处理步骤）把官方视频从 1280×720 resize 到了 832×480。这可能是为了"匹配 TI2V 5B 的预训练分辨率"而做的预处理，但实际上训练代码内部还会自己处理分辨率。

#### 所以论文的意思是什么？

论文并没有要求你手动把视频预处理成 1344×768。论文的意思是：

```
你提供: 视频文件 (任意分辨率，横屏) + I_mix 拼合首帧
训练代码自动: 
  1. cv2.resize → 1280×720 (中间格式)
  2. Bucket resize → 1344×768 (最终训练分辨率，通过 video_sample_size=1024 实现)
```

**论文中的 1344×768 是最终输入 Transformer 的分辨率，不是要求你准备的视频分辨率。** 这个分辨率来自 `ASPECT_RATIO_512['0.57'] × video_sample_size/512 = [384, 672] × 2 = [768, 1344]`（即 W=1344, H=768）。

### 9.9 分辨率转换速查表

#### 你的配置下的完整转换过程

以 `video_sample_size=1024` 为例，所有视频经过 cv2.resize 后都是 1280×720（ratio=0.5625），collate_fn 总是选 bucket '0.57' → [H=768, W=1344]。最终分辨率仅由 `video_sample_size` 和 `random_downsample_ratio` 决定，**与原视频分辨率无关**。

```
固定公式:
  最终 H = 384 × video_sample_size/512 / random_downsample_ratio
        = 384 × 1024/512 / random_downsample_ratio
        = 768 / random_downsample_ratio

  最终 W = 672 × video_sample_size/512 / random_downsample_ratio
        = 672 × 1024/512 / random_downsample_ratio
        = 1344 / random_downsample_ratio
```

#### 不同 random_downsample_ratio 下的最终训练分辨率

| random_downsample_ratio | 最终 H×W | ≈ 等效名称 | 出现概率 |
|------------------------|---------|-----------|---------|
| 3.00 | 256 × 448 | 极低分辨率 | 低 (~5%) |
| 2.50 | 307 × 538 | — | 低 |
| 2.00 | 384 × 672 | — | 低 |
| 1.50 | 512 × 896 | — | 中等 |
| 1.25 | 614 × 1075 | — | 中等 |
| **1.00** | **768 × 1344** | **≈ FFGO 论文的 1344×768** | **最高 (~35%)** |
| 0.75 | 1024 × 1792 | 高分辨率 | 中等 |

> **注意**：`random_downsample_ratio` 的具体采样概率由 `_create_special_list()` 控制，ratio=1.0 的概率最高（75% start），其他值递减。

#### 常见原视频分辨率 → 第一次 resize 的变形程度

虽然最终训练分辨率与原视频无关，但第一次 cv2.resize(1280,720) 的质量取决于原视频分辨率：

| 原视频分辨率 | 宽高比 | H拉伸倍率 | W拉伸倍率 | 变形程度 | 建议 |
|------------|--------|----------|----------|---------|------|
| **1920×1080** | 1.78 | 0.67× | 0.67× | ✅ 零变形（等比缩小） | **★★★★★ 最佳** |
| **1280×720** | 1.78 | 1.00× | 1.00× | ✅ 零变形（不变） | **★★★★★ 最佳** |
| **960×540** | 1.78 | 1.33× | 1.33× | ✅ 零变形（等比放大） | **★★★★☆ 很好** |
| **854×480** | 1.78 | 1.50× | 1.50× | ✅ 零变形（等比放大） | **★★★★☆ 好** |
| **640×360** | 1.78 | 2.00× | 2.00× | ⚠️ 等比但模糊 | **★★★☆☆ 可用** |
| **832×480** | 1.73 | 1.50× | 1.54× | ✅ 轻微变形（接近16:9） | **★★★★☆ 推荐** |
| 640×480 | 1.33 | 1.50× | 2.00× | ❌ 明显变形（4:3→16:9） | **★★☆☆☆ 不推荐** |
| 480×480 | 1.00 | 1.50× | 2.67× | ❌ 严重变形（正方形→16:9） | **★☆☆☆☆ 不推荐** |
| 480×856 | 0.56 | 0.84× | 2.67× | ❌ 严重变形（竖屏→横屏） | **★☆☆☆☆ 不推荐** |
| 256×480 | 0.53 | 1.50× | 5.00× | ❌ 极度变形 + 极度模糊 | **☆☆☆☆☆ 绝对不用** |

#### 你应该优先收集的分辨率

| 优先级 | 分辨率 | 原因 |
|--------|--------|------|
| **第1优先** | **1920×1080** (1080P) | 16:9 等比缩小，零变形，有富余细节。最常见的高清视频格式 |
| **第1优先** | **1280×720** (720P) | 完美匹配 cv2.resize 目标，零变形 |
| **第2优先** | **960×540** | 16:9，等比放大 1.33×，质量好 |
| **第2优先** | **854×480** | 16:9，等比放大 1.5×，可接受 |
| **第3优先** | **832×480** | 接近 16:9 (1.73 vs 1.78)，轻微变形，可接受 |
| 不推荐 | 各种非 16:9 分辨率 | 变形严重，训练质量下降 |

> **一句话**：找 16:9 的横屏视频，分辨率越高越好。最低不要低于 854×480。

### 9.10 最终确认：你的训练数据的分辨率是统一的还是各不相同的？

**直接回答**：送入 VAE 的最终训练分辨率**在每个 batch 内是统一的，但不同 batch 之间可能不同**（由于 `random_downsample_ratio` 变化）。

```
Batch 1: random_downsample_ratio=1.00 → 所有4个样本都是 768×1344
Batch 2: random_downsample_ratio=1.25 → 所有4个样本都是 614×1075
Batch 3: random_downsample_ratio=0.85 → 所有4个样本都是 904×1581
...
```

**不是固定 832×480。也不是所有 batch 都完全一样。** 训练过程中模型会见到多种分辨率，这正是 `--random_hw_adapt` 的设计目的。

---

## 10. 附录：关键代码速查

### 10.1 训练参数速查表

| 参数 | 你的配置值 | 在代码中的位置/作用 |
|------|----------|-------------------|
| `--pretrained_model_name_or_path` | `/home/.../Wan2.2-TI2V-5B` | 预训练模型路径 |
| `--config_path` | `wan_civitai_5b.yaml` | VAE/Transformer/调度器配置 |
| `--train_data_dir` | `ffgo_mixed_training_data` | 视频文件目录 |
| `--train_data_meta` | `train_data.json` | JSON 元数据 |
| `--height` / `--width` | 720 / 1280 | cv2.resize 目标尺寸 |
| `--video_sample_size` | 1024 | Bucket 尺寸基准 |
| `--video_sample_n_frames` | 81 | 采样帧数 |
| `--train_batch_size` | 4 | Batch size |
| `--learning_rate` | 1e-4 | 学习率 |
| `--rank` / `--network_alpha` | 128 / 128 | LoRA rank 和 alpha |
| `--num_train_epochs` | 82 (来自 config) | 训练 epoch 数 |
| `--checkpointing_steps` | 50 | Checkpoint 间隔 |
| `--validation_steps` | 50 | 验证推理间隔 |
| `--train_mode` | `ti2v` | 训练模式 |
| `--boundary_type` | `full` | 单 Transformer（非 MoE） |
| `--enable_bucket` | ✅ | 启用 Bucket 采样 |
| `--random_hw_adapt` | ✅ | 随机分辨率增强 |
| `--training_with_video_token_length` | ✅ | 基于 token 长度的动态帧数 |
| `--uniform_sampling` | ✅ | 均匀时间步采样 |
| `--gradient_checkpointing` | ✅ | 节省显存 |

### 10.2 训练脚本中命令行拼接方式

```bash
# 实际的训练启动命令（简化版）
accelerate launch --mixed_precision="bf16" \
  scripts/wan2.2/train_lora_transition.py \
  --config_path="config/wan2.2/wan_civitai_5b.yaml" \
  --pretrained_model_name_or_path=$MODEL_NAME \
  --train_data_dir=$DATASET_NAME \
  --train_data_meta=$DATASET_META_NAME \
  --height=720 --width=1280 \
  --video_sample_size=1024 --image_sample_size=1024 \
  --video_sample_n_frames=81 \
  --train_batch_size=4 \
  --num_train_epochs=5000 \
  --learning_rate=1e-04 \
  --rank=128 --network_alpha=128 \
  --train_mode="ti2v" \
  --boundary_type="full" \
  --enable_bucket --random_hw_adapt --training_with_video_token_length \
  --uniform_sampling \
  --gradient_checkpointing \
  --output_dir="/path/to/output"
```

### 10.3 训练日志中关注的关键指标

```
训练日志示例 (tensorboard / wandb):
  train_loss:    0.xxx    ← 核心指标，应逐渐下降
  step_loss:     0.xxx    ← 当前 step 的 loss
  lr:            1e-4     ← 学习率（constant scheduler 不变）

需要关注:
  - loss 是否收敛（前几百步快速下降，之后缓慢下降）
  - loss 是否异常振荡（可能是学习率太大或数据有问题）
  - 验证样本的视频质量（主观判断）
```

---

*文档生成时间：2026-05-15*
*基于 FFGO-Video-Customization 仓库代码 + VideoX-Fun 框架源码分析*
