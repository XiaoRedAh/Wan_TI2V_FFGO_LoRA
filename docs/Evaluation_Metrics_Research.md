# PVTT 场景量化评估指标调研报告

> **场景**: 电商产品宣传视频模板变换 (Product Video Template Transformation)
> **核心目标**: 主体一致性（产品外观精确保持） > 背景/动作/镜头相似度
> **模型**: Wan2.2-TI2V-5B + FFGO-style LoRA

---

## 目录

1. [核心评估需求分析](#1-核心评估需求分析)
2. [量化指标分维度推荐](#2-量化指标分维度推荐)
3. [Benchmark 体系推荐](#3-benchmark-体系推荐)
4. [VBench 适配分析](#4-vbench-适配分析)
5. [推荐实施计划](#5-推荐实施计划)

---

## 1. 核心评估需求分析

PVTT 场景的评估需要覆盖三个维度：

```
主体一致性 ★★★★★ (核心)
├── 生成视频中的产品外观是否与用户提供的产品图一致？
├── 产品的颜色、形状、纹理、细节是否得到保持？
└── 产品在不同帧中的外观是否稳定？

场景相似度 ★★★☆☆ (锦上添花)
├── 生成的视频背景与原模板视频是否相似？
├── 动作、镜头运动是否匹配？
└── 产品替换后的视频是否自然？

视频质量 ★★★☆☆ (基础保障)
├── 视频是否有明显伪影、闪烁、模糊？
├── 帧间过渡是否平滑？
└── 整体观感是否自然？
```

---

## 2. 量化指标分维度推荐

### 2.1 主体一致性指标（核心）

| 指标 | 方法 | 优点 | 缺点 | 推荐度 |
|------|------|------|------|--------|
| **CLIP-I** (Image Similarity) | 产品参考图 vs 生成视频每帧，计算 CLIP 嵌入余弦相似度，取平均 | 简单、广泛使用、与人类判断有不错的相关性 | CLIP 偏重语义而非像素级细节；对同一产品的不同角度/姿势敏感度不足 | ⭐⭐⭐⭐⭐ |
| **DINO-I** (Identity Preservation) | 使用 DINOv2 提取特征，比 CLIP 更关注结构/形状 | 对物体的结构/形状保持比 CLIP 更敏感，更适合产品评估 | 计算开销比 CLIP 大，对颜色变化的敏感度略低 | ⭐⭐⭐⭐⭐ |
| **DreamSim** | 基于扩散模型特征的感知相似度（ICCV 2025） | 比 CLIP/DINO 更接近人类视觉感知，对产品细节保持敏感 | 较新，社区采用度尚在验证 | ⭐⭐⭐⭐ |
| **VBench Subject Consistency** | DINO 特征帧间对比（当前帧 vs 前一帧 + 当前帧 vs 首帧） | 专门衡量帧间主体外观一致性，有标准实现 | 不直接衡量"生成 vs 参考产品"的相似度 | ⭐⭐⭐⭐ |

### 2.2 场景/背景相似度指标

| 指标 | 方法 | 推荐度 |
|------|------|--------|
| **CLIP-I (Background)** | 对背景区域单独计算 CLIP 相似度（需先做前景分割） | ⭐⭐⭐⭐ |
| **VBench Background Consistency** | CLIP 特征的帧间一致性 | ⭐⭐⭐ |
| **LPIPS** (Learned Perceptual Image Patch Similarity) | 逐帧对比生成视频与原模板视频的感知差异 | ⭐⭐⭐ |
| **SSIM** (测背景区域) | 像素级结构相似度，适合静态背景评估 | ⭐⭐ |

### 2.3 视频质量指标

| 指标 | 方法 | 推荐度 |
|------|------|--------|
| **VBench Motion Smoothness** | 光流 warp error 评估运动平滑度 | ⭐⭐⭐⭐ |
| **VBench Temporal Flickering** | 检测帧间闪烁/突变 | ⭐⭐⭐⭐ |
| **VBench Aesthetic Quality** | LAION 美学预测模型 | ⭐⭐⭐ |
| **VBench Imaging Quality** | 空间畸变评估 | ⭐⭐⭐ |
| **EvalCrafter CLIP-Temp** | 相邻帧 CLIP 余弦相似度 | ⭐⭐⭐ |

---

## 3. Benchmark 体系推荐

按推荐度排序：

### 3.1 VBench / VBench++（★★★★★ 强烈推荐）

**来源**: CVPR 2024 / TPAMI 2026, 上海 AI Lab
**定位**: 最全面的视频生成评估基准，16 个维度，已被 300+ 论文引用

**适合 PVTT 的维度**:
| 维度 | PVTT 相关性 |
|------|-----------|
| **Subject Consistency** | ⭐⭐⭐⭐⭐ 核心 — 产品外观帧间稳定性 |
| **Background Consistency** | ⭐⭐⭐⭐ — 场景保持 |
| **Motion Smoothness** | ⭐⭐⭐⭐ — 自然运动 |
| **Temporal Flickering** | ⭐⭐⭐⭐ — 无闪烁伪影 |
| **Aesthetic Quality** | ⭐⭐⭐ — 整体美观度 |
| **Imaging Quality** | ⭐⭐⭐ — 无压缩失真 |

**优势**:
- 代码开源，一键运行
- 支持 I2V 模型评估（VBench++ 新增）
- 有标准化的 prompt 列表和评估流程
- 社区广泛认可

**局限性**:
- 没有专门的"产品身份保持"维度（需要自行补充）
- 默认评估 prompt 偏通用场景，不是电商产品导向

### 3.2 CLIP-I + DINO-I 组合（★★★★★ 强烈推荐）

**来源**: CustomDiffusion (CVPR 2024), DreamBooth (CVPR 2023), IP-Adapter 等多篇论文
**定位**: 主体驱动生成的**事实标准**指标组合

**计算方法**:
```python
# CLIP-I: 产品参考图 vs 生成视频每帧
clip_i = mean([CLIP_similarity(ref_product, frame_i) for frame_i in generated_frames])

# DINO-I: 同上，使用 DINOv2 替代 CLIP
dino_i = mean([DINO_similarity(ref_product, frame_i) for frame_i in generated_frames])
```

**优势**:
- 直接衡量"生成的产品是否还像原始产品"
- 实现简单（20 行代码），不依赖外部 benchmark
- 与你 PVTT 场景精确对应
- DreamBooth、CustomDiffusion、IP-Adapter、FFGO 论文均在论文中使用

**局限性**:
- CLIP 空间对产品细节（纹理、logo 文字等）不够敏感
- 需要提供参考产品图作为 ground truth

### 3.3 DreamBench / DreamBench++（★★★★☆ 推荐）

**来源**: DreamBooth (CVPR 2023), MagicMe (ECCV 2024)
**定位**: 主体驱动图像/视频生成的专用 benchmark

**内容**:
- 30 个主体 × 25 个 prompt = 750 个评估样本
- 每个主体有 4-5 张参考图用于 fine-tuning
- 评估指标: CLIP-I, DINO-I, CLIP-T(ext)

**优势**:
- 专门为主体一致性设计
- 与 DreamBooth/IP-Adapter/FFGO 等方法直接匹配

**局限性**:
- 主要是图像生成 benchmark，视频版社区采纳度仍在增长
- 主体种类偏向宠物、玩具、日常物品，电商产品覆盖有限

### 3.4 EvalCrafter（★★★☆☆ 可选）

**来源**: Tencent AI Lab, 2024
**定位**: 17 个客观指标 + 人类偏好映射

**优势**:
- 指标全面（视觉质量、文本对齐、运动质量、时间一致性）
- 有从客观指标到人类偏好的映射模型
- CLIP-Temp 指标对 PVTT 场景有用

**局限性**:
- 没有专门的主体身份保持指标
- 主要面向 T2V，I2V 支持有限

### 3.5 InsertBench（★★★☆☆ 参考）

**来源**: 2025 年新 benchmark
**定位**: 视频物体插入/替换的专用评估基准

**优势**:
- 与 PVTT 场景最接近（物体替换）
- 评估插入物体的身份保持和场景融合

**局限性**:
- 较新，社区采用度未知
- 数据集和代码可用性待确认

---

## 4. VBench 适配分析

### 4.1 VBench 适合 PVTT 场景吗？

**结论: 适合，但需要扩展。**

VBench 提供的是**通用视频质量评估**框架，它解决的是"生成的视频本身是否高质量"，而不是"生成的产品是否像原始产品"。PVTT 最核心的需求（主体一致性）在 VBench 中只有 Subject Consistency 这一个维度覆盖，且它是衡量帧间主体一致性（同一视频内），不是"生成 vs 参考"的一致性。

**需要扩展的部分**:

| 需求 | VBench 覆盖？ | 需要补充什么 |
|------|:---:|------|
| 产品外观帧间稳定 | ✅ Subject Consistency | — |
| 生成产品 vs 参考产品一致 | ❌ | **CLIP-I + DINO-I**（最重要！） |
| 背景/场景相似 | ✅ Background Consistency | — |
| 运动质量 | ✅ Motion Smoothness | — |
| 电商产品场景覆盖 | ❌ | 自定义 PVTT 评估 prompt 列表 |

### 4.2 推荐的评估组合

```
评估体系 = VBench (6个维度) + CLIP-I + DINO-I + 自定义产品集

VBench 维度 (通用视频质量):
├── subject_consistency     ← 产品帧间稳定
├── background_consistency  ← 场景帧间稳定
├── motion_smoothness       ← 运动自然度
├── temporal_flickering     ← 无闪烁
├── aesthetic_quality       ← 美观度
└── imaging_quality         ← 无压缩失真

自定义指标 (产品身份保持):
├── CLIP-I (产品参考 vs 每帧生成)  ← ★ 最重要
└── DINO-I (产品参考 vs 每帧生成)  ← ★ 最重要

运行时约 5-10 分钟/视频（VBench 部分），秒级（CLIP-I/DINO-I 部分）
```

---

## 5. 推荐实施计划

### 5.1 优先级排序

| 优先级 | 指标 | 原因 |
|--------|------|------|
| **P0** | **CLIP-I + DINO-I** | 直接衡量产品身份保持，PVTT 场景最核心指标。实现简单，不依赖外部 benchmark。 |
| **P1** | **VBench (6 个维度)** | 提供通用视频质量评估，社区标准，提升论文可信度。 |
| **P2** | DreamSim | 比 CLIP/DINO 更接近人类感知，但较新。 |
| **P3** | EvalCrafter / InsertBench | 可选补充。 |

### 5.2 P0 实施：CLIP-I + DINO-I（建议先做）

**步骤**:
1. 为 PVTT 评估集的每个任务组建 (产品图, 生成视频) 对
2. 对每个生成视频的每一帧，计算与产品图的 CLIP 和 DINOv2 余弦相似度
3. 报告均值 ± 标准差

**所需环境**:
```bash
pip install torch torchvision open_clip_torch transformers
```

**实现脚本**: 约 50 行 Python，作为 `scripts/compute_metrics.py` 加入项目

**评估对象**:
- TI2V-5B LoRA 权重（你的训练结果）
- FFGO 官方 I2V-14B 权重（baseline）
- TI2V-5B 基座模型（无 LoRA，ablation）

### 5.3 P1 实施：VBench（建议第二步做）

**步骤**:
1. Clone VBench 官方仓库
2. 准备好评估视频（已通过 eval 流程生成）
3. 运行 VBench 的 `subject_consistency`、`background_consistency`、`motion_smoothness`、`temporal_flickering`、`aesthetic_quality`、`imaging_quality` 评估
4. 汇总报告

**注意事项**:
- VBench 默认评估 T2V 模型，I2V 需要自行适配 prompt → 首帧图像的映射
- VBench++ (TPAMI 2026) 已新增 I2V 支持，优先使用 VBench++ 版本

### 5.4 实施步骤总结

```
Phase 1 (当前, 1-2天): CLIP-I + DINO-I
  → scripts/compute_product_identity.py
  → 跑你的所有权重 + baseline + ablation
  → 得到主体一致性量化报告

Phase 2 (后续, 3-5天): VBench
  → 安装 VBench++
  → 适配 I2V 评估模式
  → 跑所有权重的 6 维度评估
  → 得到完整量化评估报告
```

---

## 6. 常见问题解答

### 6.1 CLIP-I / DINO-I 的工作流程

#### 它们是"基准数据集"还是"度量函数"？

**度量函数，不是基准数据集。** CLIP-I 和 DINO-I 没有自带的数据集。它们是一对数学公式：给定 (参考图, 生成视频)，输出一个相似度分数。

#### 完整工作流

```
输入:  (参考产品图, 生成视频) 的配对列表

对每个配对:
  1. 加载产品参考图 I_ref
  2. 加载生成的 N 帧视频 V_gen = [帧0, 帧1, ..., 帧{N-1}]
  3. 用 CLIP 图像编码器提取 I_ref 的嵌入向量 e_ref
  4. 对每一帧 frame_i:
     a. 用 CLIP 图像编码器提取嵌入 e_i
     b. 计算余弦相似度 sim_i = cos(e_ref, e_i)
  5. CLIP-I = mean(sim_0, sim_1, ..., sim_{N-1})
  6. DINO-I 同理，用 DINOv2 替代 CLIP

输出: 每个视频的 CLIP-I 和 DINO-I 分数（标量），以及所有视频的均值 ± 标准差
```

#### 是在你的自建评估数据集上跑，还是跑它的数据？

**在你的自建评估数据集上跑。** 你已经有了：

| 已有资产 | 路径/来源 | 状态 |
|---------|----------|------|
| PVTT 评估数据集 | `/home/hxiaoap/pvtt_evaluation_datasets/` | ✅ |
| 产品参考图 | `product_images/` (handbag_1.jpg, watch_3.jpg...) | ✅ |
| 源视频 | `videos/` (0001-handfan1.mp4...) | ✅ |
| 任务定义 | `edit_prompt/easy.json`（199 个任务） | ✅ |
| 生成视频 | `/home/hxiaoap/Wan_TI2V_FFGO_LoRA/pvtt_eval_results/`（通过 eval.sh 跑出来的） | ✅ |

**你不需要再提供任何额外数据。** 评估脚本的结构就是：

```python
for each task in easy.json:
    product_img = task["target_product_image"]     # 产品图
    generated_video = find_in_output_dir(task)      # 生成的视频
    score = compute_clip_i(product_img, generated_video)
    report.append(score)
```

#### 需要补充的信息？

当前信息已经**完全充足**。`easy.json` 里有 `source_prompt`、`target_prompt`、`video_width`、`video_height`、产品图像引用等所有需要的字段。唯一需要确认的是生成视频的输出目录结构和文件命名规范，但这个在你已有代码中已经定义了。

---

### 6.2 VBench 的工作流程

#### VBench 是跑它的数据还是我的数据？

**两种用法都可以，但出发点不同：**

```
VBench 的组成:
├── Prompt List (文本描述列表，如 "a cat running on grass")
├── 评估代码 (16个维度的度量函数实现)
└── 参考视频/图像 (部分维度需要)

用法 A: 跑 VBench 标准 benchmark (用于与社区比较)
  1. 用 VBench 提供的 prompt 列表生成视频
  2. 跑 VBench 评估代码 → 得到 16 个维度的分数
  3. 与 VBench leaderboard 上的其他模型比较

用法 B: 用自己的数据 + VBench 的度量代码 (用于精确评估)
  1. 用自己的评估数据集生成视频
  2. 对每个视频单独跑 VBench 的度量函数
  3. 得到每个维度的自定义分数
```

**对于你的 PVTT 场景，推荐用法 B**——因为 VBench 的 prompt 是通用场景（猫跑、车开、人走），与你的电商产品场景不匹配。用法 B 等价于：VBench 提供了一套"视频质量检查函数"，你拿这些函数去测自己生成的产品视频。

#### 如何组织为 FFGO 可接受的输入？

对于用法 B，流程是：

```
你的生成视频 (.mp4)
  ↓
VBench 的各个评估函数 (独立运行)
  ├── subject_consistency(video)  → 0.87
  ├── background_consistency(video) → 0.92
  ├── motion_smoothness(video)    → 0.95
  ├── temporal_flickering(video)  → 0.03
  ├── aesthetic_quality(video)    → 0.72
  └── imaging_quality(video)      → 0.68
```

VBench 的每个维度是一个**独立的 Python 模块**，输入就是一个视频文件路径，输出一个标量分数。你不需要"组织 FFGO 格式的输入"——VBench 的评估代码不关心视频是怎么生成的。

#### 要跑多少个数据？

- **用法 A（标准 benchmark）**: VBench 提供 ~900 个 prompt，每个 prompt 生成 1 个视频 = 900 个视频需要生成和评估。对于 I2V 模型，你需要为每个 prompt 准备一张首帧图像。全量评估 + 生成约需 **数小时到 1 天**（取决于模型推理速度）。
- **用法 B（你当前数据集）**: 199 个任务，每个任务 1 个视频 = 199 个视频。VBench 评估本身很快——约 5-10 秒/视频 × 6 个维度 ~= **30-60 分钟**。加上生成视频的时间（你的 eval.sh 已经生成了），纯评估不到 1 小时。

#### TI2V 模型能评估吗？

**能。** 我之前说"VBench++ 支持 I2V"指的是 VBench++ 为 I2V 模型提供了配套的**输入图像**（Image Suite），这样 I2V 模型不需要自己找首帧。但这只对"用法 A（标准 benchmark）"有影响。

对于"用法 B（你的数据）"，**模型类型完全不影响评估**。VBench 的度量函数只看生成的视频文件——它不关心这个视频是 TI2V、I2V、T2V 还是真人拍摄的。只要有一个 `.mp4` 文件，VBench 就能打分。

**一句话：你的 TI2V-5B 模型完全可以用 VBench 评估，选用法 B 即可。**

#### 评估时间估算

| 步骤 | 数据量 | 耗时 (GPU) |
|------|--------|------|
| 生成视频 | 199 个任务 × 1 个 LoRA | 已完成（eval.sh） |
| VBench 6 个维度 | 199 个视频 × 6 维 × ~5s | ~30 min |
| CLIP-I + DINO-I | 199 个视频 × 2 指标 × ~2s | ~15 min |
| **合计（纯评估）** | | **< 1 小时** |

> 以上耗时基于 **GPU (H800)** 计算。详见下面 6.4 的解释。

---

### 6.3 产品未出现在某些帧时，CLIP-I 如何计算？

这是一个实际问题——FFGO 视频的前 4 帧（Fc=4）已被丢弃，但产品仍可能在某些帧中被遮挡、移出画面、或模型暂时"忘记"了产品。

#### 三种处理策略

| 策略 | 方法 | 优点 | 缺点 |
|------|------|------|------|
| **A. 全部帧平均** | `mean(CLIP_sim(产品图, 帧_i) for all i)` | 简单，隐式惩罚产品消失 | 产品短暂遮挡会拉低分数 |
| **B. 仅产品可见帧** | 先用 GroundingDINO 检测哪些帧有产品，只对这些帧计算 | 精确，不受遮挡影响 | 需要额外的检测模型，引入新的误差来源 |
| **C. 报告三个值** | 同时报告 `mean`、`max`、`std`，并用 `max` 作为主要指标 | 信息全面，`max` 反映"模型有没有能力生成正确的产品"，`std` 反映"产品外观稳定性" | 指标数量增加 |

#### 推荐：策略 C（报告三个值，以 max 为主）

```python
# 伪代码
similarities = []
for frame in video_frames:
    sim = CLIP_cosine_similarity(product_img, frame)
    similarities.append(sim)

clip_i_mean  = mean(similarities)   # 综合指标
clip_i_max   = max(similarities)    # ★ 主要指标：模型"能做到多好"
clip_i_std   = std(similarities)    # 稳定性：产品外观的帧间波动
```

**为什么 max 作为主要指标是合理的**：PVTT 的核心目标是"产品能不能被正确渲染"。如果某帧产品清晰可见（高相似度），说明模型**有**生成正确产品的能力。其他帧相似度低可能是遮挡或镜头切换导致的，不代表模型无法保持产品身份。

同时报告 `std` 可以区分两种失败模式：
- `max` 高 + `std` 低 → 产品全程稳定 ✅
- `max` 高 + `std` 高 → 产品时有时无，身份保持不稳定 ⚠️
- `max` 低 + `std` 低 → 模型完全没学会产品外观 ❌

#### DINO-I 同理

DINO 对物体结构/形状更敏感，因此遮挡对 DINO 的影响比 CLIP 小（DINO 的特征空间对局部可见的物体仍有较好的判别力）。DINO-I 的 frame-wise 行为与 CLIP-I 一致，同样推荐报告 mean / max / std。

---

### 6.4 评估需要 GPU 吗？

**需要 GPU。** 虽然这些都是"离线评估指标"不需要做模型推理，但它们仍然依赖**预训练的视觉特征提取模型**：

| 指标 | 依赖的模型 | 模型大小 | 需要 GPU？ |
|------|----------|---------|:---:|
| **CLIP-I** | CLIP ViT-L/14 或 ViT-H/14 | ~400M-1B params | ✅ |
| **DINO-I** | DINOv2 ViT-L/14 | ~300M params | ✅ |
| **VBench Subject Consistency** | DINO ViT-B/16 | ~86M params | ✅ |
| **VBench Background Consistency** | CLIP ViT-B/32 | ~150M params | ✅ |
| **VBench Motion Smoothness** | RAFT (光流模型) | ~5M params | ✅ |
| **VBench Temporal Flickering** | 纯像素计算 | 无 | ❌ 可用 CPU |
| **VBench Aesthetic Quality** | LAION Aesthetic Predictor (ViT-L/14 based) | ~300M params | ✅ |
| **VBench Imaging Quality** | MUSIQ (基于 ViT 的质量评估) | ~300M params | ✅ |

#### 算一笔账

你的评估规模：199 个视频 × 81 帧 = **~16,000 帧**。

- **CLIP-I / DINO-I**：16,000 次 CLIP forward pass + 16,000 次 DINO forward pass
  - GPU (H800): ~0.01s/帧 × 32,000 = **~5 分钟**
  - CPU: ~2s/帧 × 32,000 = **~18 小时**

- **VBench Subject Consistency**：16,000 次 DINO forward pass
  - GPU: **~3 分钟**
  - CPU: **~9 小时**

**结论**：在你的 H800 上跑（评估脚本里加 `device='cuda'`），纯评估 < 1 小时。用 CPU 的话要一天以上，不现实。

评估脚本提交为 sbatch job 即可：

```bash
# 评估专用的 sbatch（单 GPU，1-2 小时足够）
sbatch slurm/eval_metrics.sbatch
```

> `slurm/eval_metrics.sbatch` 项目里已存在，需要确认其内部逻辑是否适配当前需求。

---

*文档生成时间：2026-05-18*
*基于 VBench/VBench++、DreamBench、EvalCrafter、CLIP/DINO 文献调研*
*基于 VBench/VBench++、DreamBench、EvalCrafter、CLIP/DINO 文献调研*
