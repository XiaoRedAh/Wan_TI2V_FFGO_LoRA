# FFGO 论文训练数据集构建：完整调研与解读

> **论文**: First Frame Is the Place to Go for Video Content Customization (CVPR 2026)
> **作者**: Jingxi Chen, Zongxia Li, Zhichao Liu 等 (University of Maryland, USC, MIT)
> **基础模型**: Wan2.2-I2V-A14B (MoE, 14B active parameters)
> **训练策略**: LoRA 少样本微调 (rank=128), 仅 50 个训练样本

---

## 目录

1. [数据集构建全景概览](#1-数据集构建全景概览)
2. [数据采集阶段](#2-数据采集阶段)
3. [数据筛选与过滤](#3-数据筛选与过滤)
4. [VLM 驱动的数据处理流水线](#4-vlm-驱动的数据处理流水线)
5. [训练数据格式与组装](#5-训练数据格式与组装)
6. [分辨率与帧数分析](#6-分辨率与帧数分析)
7. [训练配置总览](#7-训练配置总览)
8. [与官方仓库实际训练数据的对应关系](#8-与官方仓库实际训练数据的对应关系)
9. [对我们构建训练数据集的启示](#9-对我们构建训练数据集的启示)

---

## 1. 数据集构建全景概览

### 1.1 整体流程图

```mermaid
flowchart TD
    A["📂 数据采集\nHOIGen-1M (~2000) + Veo 3 (5) + 授权视频 (200)\n= 2205 候选视频"] --> B["🔍 人工筛选\n前景清晰可分割、物体边界完整\n有明确交互、背景不杂乱"]
    B --> C["✂️ 视频标准化\n裁剪至 81 帧 (约3-6秒)"]
    C --> D["🏷️ 人工标注元素\n每个视频标注需分割的元素名称\n例如: man, cake, Christmas hat"]
    D --> E["🤖 VLM 处理阶段\nGemini-2.5-Pro"]
    E --> E1["元素提取\nObject Extraction"]
    E --> E2["背景清理\nObject Removal"]
    E --> E3["Caption 生成\nCaption Generation"]
    E1 --> F["🎯 SAM 2 精细化\n去除白色背景 → RGBA 抠图"]
    E2 --> G["🖼️ 干净背景图"]
    F --> H["🧩 拼合首帧 I_mix\n画布 1280×720\n左侧: RGBA 前景竖排\n右侧: 背景居中"]
    G --> H
    H --> I["📝 组装训练数据\n(I_mix, C_trans, V_mix)\nC_trans = 'ad23r2...' + C"]
    E3 --> I
    C --> I
    I --> J["🎯 50 个训练样本"]
    J --> K["🚀 LoRA 训练\nWan2.2-I2V-A14B\nrank=128, lr=1e-4\n2×H200, ~10小时"]

    style A fill:#e1f5ff
    style J fill:#fff3cd
    style K fill:#d4edda
```

### 1.2 关键数字一览

| 指标 | 数值 |
|------|------|
| 候选视频总数 | 2,205 |
| 最终训练样本数 | **50 个视频** |
| 筛选率 | 仅 ~2.3% |
| 每个视频帧数 | 81 帧 |
| 训练分辨率 | 1344 × 768 |
| 推理分辨率 | 1280 × 720 |
| 数据分布 | 人-物交互 60%, 人-人交互 14%, 元素插入 20%, 机器人操控 6% |
| 参考元素上限 | 4 个前景 + 1 个背景 = 共 5 个 |

---

## 2. 数据采集阶段

### 2.1 数据来源

FFGO 的训练数据来自三个渠道：

```mermaid
pie title 候选视频来源分布 (2205 total)
    "HOIGen-1M (~2000)" : 2000
    "授权短视频 (200)" : 200
    "Veo 3 演示视频 (5)" : 5
```

#### 来源 1：HOIGen-1M (~2000 clips)

- **全称**: Human-Object Interaction Generation - 1 Million
- **性质**: 大规模人-物交互视频数据集
- **采样方式**: 随机选取其中一个文件夹的视频片段
- **特点**: 包含丰富的人与物体交互场景，是 FFGO 训练数据的**最主要来源**（占候选集的 ~90%）
- **为什么选它**: FFGO 的核心应用场景之一就是物体替换/插入，HOIGen-1M 中的人-物交互视频天然适合作为训练数据

#### 来源 2：Veo 3 演示视频 (5 个)

- **来源**: Wiedemer et al., "Video models are zero-shot learners and reasoners", 2025
- **数量**: 全部 5 个 Veo 3 官方演示视频
- **为什么选它**: Veo 3 是 Google 的 SOTA 视频生成模型，其演示视频质量极高、场景多样，可以作为高质量补充

#### 来源 3：授权短视频 (200 个)

- **来源**: 授权的短视频内容
- **数量**: 200 个
- **作用**: 补充真实世界场景的多样性

### 2.2 为什么只需要这么少的数据？

这是 FFGO 论文的核心哲学。作者并没有从零开始训练一个视频定制模型，而是在**已经具备强大先验能力的预训练 I2V 模型**上做轻量级 LoRA 适配：

```
FFGo 的前提条件:
  预训练的 Wan2.2-I2V-A14B 已经见过海量视频数据（数百万到数亿级别）
  → 模型已经"知道"什么是物体、场景、运动、交互
  → FFGo 只需要"教会"模型一个新的技能：从拼贴首帧中提取元素并融合

类比:
  预训练模型 = 一个已经精通绘画的艺术家
  LoRA 微调 = 教他一种新的构图技巧（仅需少量示范）
```

论文中明确指出：其他 SOTA baseline（VACE、SkyReels-A2）在**数百万**样本上训练，而 FFGo 仅用 20-50 个样本就超越了它们。这说明 FFGo 的方法利用了模型的先天能力，而不是重新学习。

---

## 3. 数据筛选与过滤

### 3.1 筛选流程

从 2,205 个候选视频缩减到 50 个，这是一轮严格的人工筛选：

```mermaid
flowchart LR
    A["2205 候选视频"] --> B{"人工评估\n视频质量"}
    B -->|"通过"| C{"前景可分割?"}
    C -->|"是"| D{"物体边界完整?"}
    D -->|"是"| E{"有明确交互?"}
    E -->|"是"| F{"背景不杂乱?"}
    F -->|"是"| G["✅ 入选\n50 个视频"]
    B -->|"否"| H["❌ 丢弃"]
    C -->|"否"| H
    D -->|"否"| H
    E -->|"否"| H
    F -->|"否"| H
```

### 3.2 筛选标准详解

论文明确提出了以下筛选标准：

| 标准 | 含义 | 为什么重要 |
|------|------|----------|
| **前景清晰可分割** | 视频中的物体/人物与背景有明显的视觉分界 | 确保后续 VLM+ SAM2 能准确提取元素 |
| **物体边界完整** | 物体在画面中完整可见，不被遮挡 | 保证提取的 RGBA 元素质量高 |
| **有明确交互** | 视频中有人与物、物与物、或人与人的交互 | FFGO 的核心训练目标是"融合多个元素" |
| **背景不杂乱** | 背景相对简洁，没有过多干扰元素 | 降低分割和背景清理的难度 |
| **单对象或多对象交互** | 包含至少一个可分割的交互对象 | 这是训练数据"有用"的基本前提 |

### 3.3 最终数据集分布

50 个训练样本涵盖 4 个场景类别：

```mermaid
pie title 训练数据场景分布 (50 videos)
    "人-物交互 (Human-Object)" : 30
    "元素插入 (Element Insertion)" : 10
    "人-人交互 (Human-Human)" : 7
    "机器人操控 (Robot Manipulation)" : 3
```

| 类别 | 占比 | 数量 | 典型场景 |
|------|------|------|---------|
| **人-物交互** | 60% | ~30 | 人拿杯子、人戴帽子、人操作工具等 |
| **人-人交互** | 14% | ~7 | 两人对话、递给物品、合作操作等 |
| **元素插入** | 20% | ~10 | 在场景中插入新物体、替换元素等 |
| **机器人操控** | 6% | ~3 | 机械臂抓取、操控物体等 |

> **注意**: 这是论文中描述的完整 FFGO 原版数据集分布。官方仓库中提供的 11 个训练示例只是其中的一个子集（可能是 HOIGen-1M 来源的部分），用于开源演示。

---

## 4. VLM 驱动的数据处理流水线

这是 FFGO 数据管线的核心。论文使用 **Gemini-2.5-Pro**（Google 的统一视觉语言模型）在三个关键步骤中发挥作用。

### 4.1 VLM 角色总览

```mermaid
flowchart TD
    subgraph VLM["Gemini-2.5-Pro 的三个角色"]
        R1["🎯 角色1: 对象提取\nObject Extraction\n输入: 首帧 + 元素名称\n输出: 前景元素图像 (白色背景)"]
        R2["🧹 角色2: 背景清理\nObject Removal\n输入: 首帧 + 要移除的元素\n输出: 干净背景图像"]
        R3["📝 角色3: 描述生成\nCaption Generation\n输入: RGBA元素 + 背景 + 视频\n输出: 描述性 caption"]
    end

    style VLM fill:#e8f5e9
```

### 4.2 角色 1：对象提取 (Object Extraction)

#### 完整 Prompt 模板 (Figure 8)

```
Given the input image, extract the subset {IDENTIFIED OBJECT}
(i.e., only the specified foreground objects) — return them alone with
no resizing, compression, or background so the output resolution
exactly matches the original image.
```

#### 中文翻译

```
给定输入图像，提取子集 {已识别对象名称}（即仅提取指定的前景对象）——
单独返回它们，不进行任何缩放、压缩或背景处理，使输出分辨率与原始图像完全一致。
```

#### 工作流程

```
输入:
  ├── 首帧图像 I (从视频中提取的第一帧)
  └── 人工标注的元素名称列表 (如 "man, cake, Christmas hat")

Gemini-2.5-Pro 处理:
  对每个标注元素，生成仅含该元素的图像
  保持原始分辨率和比例

输出:
  └── 每个元素的独立图像（白色背景）
```

#### 关键要求

- **不缩放** (no resizing): 保持元素原始比例
- **不压缩** (no compression): 保持原始画质
- **无背景** (no background): 白色背景以便后续 SAM2 处理

### 4.3 角色 2：背景清理 (Object Removal)

#### 完整 Prompt 模板 (Figure 9)

```
Given the input image, remove the subset {IDENTIFIED OBJECTS}
entirely. Return the edited image only — it must preserve the source
resolution (no scaling or compression) and contain neither the specified
objects nor any artifacts of their removal.
```

#### 中文翻译

```
给定输入图像，完全移除子集 {已识别对象名称}。仅返回编辑后的图像——
它必须保留原始分辨率（无缩放或压缩），既不包含指定对象，也不含任何移除痕迹。
```

#### 工作流程

```
输入:
  ├── 首帧图像 I
  └── 要移除的元素名称列表

Gemini-2.5-Pro 处理:
  使用图像修复/生成能力，移除指定元素
  填充移除区域，使其与背景自然融合

输出:
  └── 干净背景图像（所有指定元素已移除，无痕迹）
```

#### 为什么需要干净背景？

FFGO 的核心设计是在推理时让用户提供自己的产品/元素 + 背景。训练时构造的拼贴首帧中，右半部分的背景就是从原始视频的首帧中"移除元素"后得到的——这样模型在训练时就看到的是"分离的元素 + 分离的背景"，推理时才能理解用户提供的"产品图 + 背景"的组合。

### 4.4 SAM 2 精细化处理

Gemini 输出的元素图像（白色背景）不能直接使用，需要经过 SAM 2 进一步处理：

```
Gemini 输出 (白色背景的元素图)
        ↓
   SAM 2 分割
   (Segment Anything Model 2)
        ↓
   去除白色背景
   保留 RGBA 四通道
   (含透明度 Alpha 通道)
        ↓
   纯 RGBA 抠图
   (可直接拼合，无白色残留)
```

**为什么需要 SAM 2 而非直接用白色背景？**

1. **视觉清晰度**: RGBA 的透明背景让模型能清晰区分前景轮廓和背景
2. **白色物体问题**: 白色背景在浅色物体（如白猫、白色产品）上会造成混淆
3. **拼合效果**: 在画布上拼合时，RGBA 元素可以无缝叠加，不会产生白色方块
4. **边界精度**: SAM 2 提供的像素级分割比 Gemini 的生成式提取更精确

论文还提到可以使用 **Adobe Photoshop** 替代 SAM 2，但 SAM 2 是自动化方案。

### 4.5 角色 3：Caption 生成 (Caption Generation)

#### 完整 Prompt 模板 (Figure 11)

```
Task Description:
You are given a video and several images. Generate a descriptive caption
for the video that prominently features the components shown in the
images. Wrap your final text in <caption>...</caption> tags. The caption
must highlight the significance and role of these components throughout
the video, while omitting filler such as "The scene unfolds with a
whimsical and heartwarming narrative, emphasizing the simple joys of
life through the Teddy Bear's endearing actions".

Examples of Descriptive Captions:
1. Film quality, professional quality, rich details. The video begins
   to show the surface of a pond, and the camera slowly zooms in to a
   close-up. The water surface begins to bubble, and then a blonde
   woman is seen coming out of the lotus pond soaked all over, showing
   the subtle changes in her facial expression.
2. A professional male diver performs an elegant diving maneuver from
   a high platform. Full-body side view captures him wearing bright
   red swim trunks in an upside-down posture with arms fully extended
   and legs straight and pressed together. The camera pans downward
   as he dives into the water below.
```

#### 中文翻译

```
任务描述:
您将获得一个视频和若干图像。为视频生成一个描述性字幕，显著突出图像中
所示的组件。将最终文本包裹在 <caption>...</caption> 标签中。字幕必须
强调这些组件在整个视频中的重要性和作用，同时省略填充词，如"场景以一个
异想天开且温暖人心的叙事展开，通过泰迪熊可爱的动作强调生活的简单乐趣"。

描述性字幕示例:
1. 电影级品质、专业品质、细节丰富。视频开始显示池塘水面，镜头缓慢推近
   特写。水面开始冒泡，随后一位金发女子全身湿透地从荷塘中出现，展现其
   面部表情的微妙变化。
2. 一名专业男性跳水运动员从高台完成优雅的跳水动作。全身侧面视角捕捉到
   他穿着亮红色泳裤，呈倒立姿势，双臂完全伸展，双腿并拢伸直。镜头随他
   向下俯拍，直至他跃入下方水中。
```

#### 输入信息

```
提供给 Gemini 的内容:
  ├── 单个元素的 RGBA 抠图 (从 SAM 2 得到)
  ├── 干净背景图 (从 Object Removal 得到)
  └── 完整的 81 帧视频
```

#### Caption 的质量要求

1. **显著突出组件**: Caption 必须描述图像中的各个组件在视频中的角色
2. **不含填充词**: 禁止使用空洞的叙事性填充（如"whimsical narrative"）
3. **强调重要性**: 描述每个组件在视频中的重要性和作用
4. **标签包裹**: 必须以 `<caption></caption>` 标签包裹

### 4.6 推理时的 Prompt Enhancement (Figure 12)

除了训练数据的 caption 生成，FFGO 还提供了一个推理时可选的 prompt 增强模板：

```
Task Description:
You will be given a prompt and several images for video generation.
Your task is to make the prompt richer in description so the model
can understand better. Enclose your caption within <caption></caption>
tags. The caption must emphasize the significance and role of these
components (and some description of each component) throughout the
video. Your caption should exclude unnecessary information such as
"The scene unfolds with a whimsical and heartwarming narrative,
emphasizing the simple joys of life through the Teddy Bear's
endearing actions".

Example of a Descriptive Caption:
1. Film quality, professional quality, rich details. ...
2. A professional male diver performs an elegant diving maneuver ...

Prompt to Optimize:
{Insert your test prompt to optimize here}
```

---

## 5. 训练数据格式与组装

### 5.1 拼合首帧 (I_mix) 的构造

这是 FFGO 最关键的训练数据设计：

```
画布大小: 1280 × 720 (论文原版) 或 1024 × 512 (代码中)

┌──────────────────────────────────────────┐
│            │                             │
│  O_1 (RGBA)│                             │
│  O_2 (RGBA)│      B (干净背景居中)        │
│  O_3 (RGBA)│                             │
│  O_4 (RGBA)│                             │
│            │                             │
│  左侧 1/3  │        右侧 2/3             │
└──────────────────────────────────────────┘
```

**布局规则**:
- **左侧**: 所有前景 RGBA 元素**竖排排列**，自动缩放以适应左侧区域
- **右侧**: 干净背景图**居中放置**
- **背景色**: 黑/灰色填充（非元素区域）

### 5.2 过渡短语 (C_trans)

训练时每个样本的 prompt 格式：

```
C_trans = "<transition>" + C
        = "ad23r2 the camera view suddenly changes" + C
```

| 组成部分 | 内容 | 作用 |
|---------|------|------|
| **`ad23r2`** | 无意义触发词 | LoRA 训练时绑定"从拼贴首帧提取元素并融合"的行为（类似 DreamBooth 的 `sks`） |
| **`the camera view suddenly changes`** | 语义锚点 | 提供"场景突变"的语义引导 |
| **`C`** | Gemini 生成的描述性 caption | 描述视频内容和各元素的角色 |

**为什么 `ad23r2` 是无意义的？** 如果使用有意义词汇（如 "transform"），该词在预训练时已有固定语义，LoRA 微调会与原有含义冲突。使用无意义 token 可以从零开始绑定新语义，不干扰预训练知识。

### 5.3 完整训练样本格式

每个训练样本是一个三元组：

```
Training Sample = (I_mix, C_trans, V_mix)

其中:
  I_mix (首帧)          = 拼合了 RGBA 元素 + 干净背景的合成图像
  C_trans (文本条件)     = "ad23r2 the camera view suddenly changes" + 描述性 caption
  V_mix (目标视频)       = 原始 81 帧视频
```

在训练代码中的实际处理 (`dataset_transition.py`)：

```python
# 关键细节：训练视频的前 4 帧被替换为参考图像
if i < 4:
    resized_frame = ref_image  # ref_image = I_mix

# 所有帧被 resize 到统一分辨率（如 672×384）
# 然后送入 VAE 编码 → latent space → DiT 去噪训练
```

**为什么前 4 帧替换为 I_mix？** 这利用了 Wan2.2 VAE 的时间压缩比=4 的特性。VAE 将每 4 帧压缩为 1 个 latent 时间步，前 4 帧对应第一个 latent 时间步。训练时让模型看到"前 4 帧=拼贴首帧 → 后续帧=正常视频"，从而学会"从拼贴过渡到正常"的行为。

### 5.4 训练数据的 JSON 格式

官方仓库中训练数据的标准格式为 JSON 数组：

```json
[
  {
    "file_path": "videos/11.mp4",
    "text": "ad23r2 the camera view suddenly changes. A fascinating demonstration of robotic dexterity unfolds, showcasing two advanced robot hands equipped with intricate mechanisms and green-tipped fingers...",
    "type": "video",
    "image_path": "/path/to/combined_images/video_11_combined.png"
  },
  {
    "file_path": "videos/12.mp4",
    "text": "ad23r2 the camera view suddenly changes. A hand carefully drops a bright blue plastic cap...",
    "type": "video",
    "image_path": "/path/to/combined_images/video_12_combined.png"
  }
]
```

各字段说明：

| 字段 | 类型 | 说明 |
|------|------|------|
| `file_path` | string | 视频文件的相对路径（相对于 data_dir） |
| `text` | string | 完整训练 prompt，以 `ad23r2 the camera view suddenly changes` 开头 |
| `type` | string | 固定为 `"video"` |
| `image_path` | string | 拼合首帧图像的绝对路径（用于训练时的参考图像） |

### 5.5 训练代码如何处理数据

从 `dataset_transition.py` 和 `train_lora_transition.py` 中可以得知：

```python
# 1. ImageVideoDataset 加载 JSON 文件
train_dataset = ImageVideoDataset(
    args.train_data_meta,    # train_data.json 路径
    args.train_data_dir,     # 视频所在目录
    video_sample_size=512,   # 视频采样尺寸
    video_sample_n_frames=81, # 帧数
    enable_bucket=True,      # 启用 bucket 采样
)

# 2. Bucket 采样策略: 根据视频原始分辨率，选择最接近的 bucket
#    aspect_ratio 从 ASPECT_RATIO_512 中定义
#    如 {0.5625: [512, 910], 1.0: [704, 704], 1.7778: [912, 512], ...}

# 3. 对每帧做 CenterCrop + Resize 到 bucket 尺寸
#    然后 Normalize(mean=0.5, std=0.5)

# 4. 送入 VAE → latent → DiT 去噪
```

---

## 6. 分辨率与帧数分析

### 6.1 论文中的分辨率设定

| 阶段 | 分辨率 | 说明 |
|------|--------|------|
| **首帧画布** | 1280 × 720 | 元素拼合的画布尺寸 |
| **训练分辨率** | **1344 × 768** | 实际送入模型训练的尺寸 |
| **推理分辨率** | 1280 × 720 | 推理时输出的视频尺寸 |
| **帧数** | 81 帧 | 统一裁剪至 81 帧 |
| **输出帧数** | 77 帧 | 丢弃前 4 帧（Fc=4）后 |

### 6.2 为什么训练分辨率是 1344×768 而非 1280×720？

论文中解释这是为了给 bucket 采样留出空间。在训练代码中：

- 原始视频被加载后，会根据 bucket 策略进行 resize + center crop
- 1344×768 是一个略大的画布，允许训练时进行随机裁剪增强
- 接近 1280×720（720P）的宽高比 (1.75 vs 1.78)
- 1344 和 768 都是 16 的倍数，方便 VAE 的 8× 空间压缩

### 6.3 帧数设定: 为什么是 81 帧？

Wan2.2 的 VAE 使用**时间压缩比=4**。VAE 要求帧数为 `4n + 1`：

```
81 = 4 × 20 + 1 ✓
```

VAE 编码: 81 帧 → latent 时间维度 = (81-1)/4 + 1 = **21 步**

数据集中原始视频的帧长情况：

| 数据集 | 典型帧长 | 说明 |
|--------|---------|------|
| 论文原版 (50 个) | 81 | 全部统一裁剪至 81 |
| 官方示例 (11 个) | 81 | 832×480, 24fps, 3.375s |
| 自建数据集 (32 个) | 81 (大部分) | 部分为 70, 72, 80 |

---

## 7. 训练配置总览

### 7.1 论文原版训练配置

| 参数 | 值 |
|------|------|
| 基础模型 | Wan2.2-I2V-A14B (MoE, 两个去噪 Transformer) |
| LoRA rank | 128 |
| LoRA alpha | (未明确公开) |
| LoRA 目标模块 | k, v, q, o, ffn.0, ffn.2 |
| 优化器 | AdamW |
| 学习率 | 1 × 10⁻⁴ |
| 权重衰减 | 3 × 10⁻² |
| epsilon | 1 × 10⁻¹⁰ |
| batch size | 4 |
| 训练分辨率 | 1344 × 768 |
| 帧数 | 81 |
| 采样器 | Flow Matching, Euler, shift=5.0 |
| 时间步 | 1000 |
| GPU | 2 × NVIDIA H200 |
| 训练时间 | 每个 Transformer ~5h，共 ~10h |
| MoE boundary | 0.900 |

### 7.2 官方代码中的训练配置

```yaml
# VideoX-Fun/config/wan2.2/wan_civitai_i2v.yaml 关键参数
transformer_additional_kwargs:
  boundary: 0.900          # MoE 高低噪声分界
  # I2V-A14B 有两个 Transformer:
  # - low-noise (boundary=0.900 以上，处理低噪声阶段)
  # - high-noise (boundary=0.900 以下，处理高噪声阶段)

vae_kwargs:
  temporal_compression_ratio: 4   # 时间压缩比 (Fc=4 的来源)
  spatial_compression_ratio: 8    # 空间压缩比

scheduler_kwargs:
  shift: 5.0
  num_train_timesteps: 1000
```

---

## 8. 与官方仓库实际训练数据的对应关系

### 8.1 论文 50 个 vs 仓库 11 个

官方 GitHub 仓库 (`FFGO-Video-Customization`) 中的 `Data/train/` 目录仅包含 **11 个训练视频**，而非论文中描述的 50 个。

| 维度 | 论文描述 | 官方仓库 |
|------|---------|---------|
| 训练样本数 | 50 | 11 |
| 数据来源 | HOIGen-1M + Veo 3 + 授权视频 | 未知（可能来自 HOIGen-1M 子集） |
| 分辨率 | 1344×768 (训练用) | 832×480 (视频原始分辨率) |
| 帧数 | 81 | 81 |
| 场景分布 | 4 类 (人-物60%, 人-人14%, 元素插入20%, 机器人6%) | 混合 |

官方仓库的 11 个视频 ID: `11, 12, 13, 14, 15, 16, 17, 111, 171, 284, 294`

视频内容涵盖:
- 机器人手操控物体 (video_11, 19, 21)
- 人-物交互 (video_12, 16, 24, 25)
- 多人场景 (video_15, 294)
- 视觉元素融合 (video_13, 18)

### 8.2 仓库中提供的测试数据

`Data/combined_first_frames/` 包含 24 张测试用拼合首帧 (0-data.csv)，用于推理演示。

---

## 9. 对我们构建训练数据集的启示

### 9.1 核心原则

1. **质量 > 数量**: FFGO 用 50 个高质量样本超越百万级训练的 baseline，关键在于数据质量而非数量
2. **统一分辨率**: 训练数据最好统一到一个分辨率（或兼容的 bucket），避免分辨率差异过大影响收敛
3. **统一帧数**: 81 帧（4n+1）是 Wan2.2 VAE 的最佳帧设置
4. **清晰的前景分割**: 每个训练样本的前景元素需要能被准确定位和分割
5. **Caption 质量**: 描述性 caption 应突出各个元素在视频中的角色和重要性

### 9.2 数据构建检查清单

在构建自己的 FFGO 风格训练数据时，建议检查以下几点：

- [ ] 视频是否清晰可辨？前景与背景是否容易分离？
- [ ] 视频中是否有明确的"主体"（人或物）？
- [ ] 视频帧数是否统一为 81（或 4n+1）？
- [ ] 视频分辨率是否统一或兼容？
- [ ] 首帧是否包含了足够的视觉信息？
- [ ] caption 是否突出描述了参考元素？
- [ ] 拼合首帧的布局是否正确（元素左，背景右）？

---

*文档生成时间：2026-05-15*
*基于 FFGO 论文 (arXiv:2511.15700v1)、官方仓库代码及训练数据实地分析*
