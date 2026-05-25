# FFGO 训练数据构建流水线：代码审查与解读

> **审查范围**: `tools/ffgo_dataset_pipeline.py`（主流水线）、`tools/prepare_training_data.py`（数据合并脚本）、`configs/ffgo_dataset_pipeline.yaml`（配置文件）
> **审查日期**: 2026-05-16

---

## 目录

1. [整体架构：两套流水线](#1-整体架构两套流水线)
2. [流水线 A：ffgo_dataset_pipeline.py 详解](#2-流水线-affgo_dataset_pipelinepy-详解)
3. [流水线 B：prepare_training_data.py 详解](#3-流水线-bprepare_training_datapy-详解)
4. [与 FFGO 原论文的对齐度分析](#4-与-ffgo-原论文的对齐度分析)
5. [代码 Bug 与潜在问题](#5-代码-bug-与潜在问题)
6. [改进建议](#6-改进建议)

---

## 1. 整体架构：两套流水线

你的项目中有**两套不同用途的数据处理脚本**，它们解决的是不同阶段的问题：

```mermaid
flowchart TD
    subgraph PIPELINE_A["流水线 A: ffgo_dataset_pipeline.py （从零构建）"]
        A1["📁 原始视频\n(任意分辨率, 任意帧数)"] --> A2["🔍 过滤\n(帧数≥81, 短边≥480\n清晰度≥50)"]
        A2 --> A3["📋 加载人工标注\nobject_list.jsonl"]
        A3 --> A4["🤖 VLM 对象提取\n(Gemini API)"]
        A4 --> A5["🤖 VLM 背景清理\n(Gemini API)"]
        A5 --> A6["🎯 SAM2 细化 RGBA\n(可选)"]
        A6 --> A7["🧩 合成首帧 I_mix\n(left_column_ratio=0.34)"]
        A7 --> A8["✂️ 裁剪到 81帧 1280×720"]
        A8 --> A9["📝 VLM 生成 Caption"]
        A9 --> A10["📦 输出 train_data.json\n+ videos/ + combined_images/"]
    end

    subgraph PIPELINE_B["流水线 B: prepare_training_data.py （已有数据集合并）"]
        B1["官方数据集\n(已有 train_data.json)"] --> B3["合并 + resize\n→ 统一格式输出"]
        B2["自建数据集\n(已有 train_data.json)"] --> B3
        B3 --> B4["📦 输出混合 train_data.json\n+ videos/ + combined_images/"]
    end

    PIPELINE_A -->|"最终产出"| FINAL["用于 ffgo_train 环境\n训练的数据集"]
    PIPELINE_B -->|"最终产出"| FINAL

    style PIPELINE_A fill:#d4edda
    style PIPELINE_B fill:#e3f2fd
```

| 维度 | 流水线 A (`ffgo_dataset_pipeline.py`) | 流水线 B (`prepare_training_data.py`) |
|------|--------------------------------------|--------------------------------------|
| **用途** | 从原始视频**从零构建** FFGO 风格训练数据 | 将**已有的**多个数据集合并统一 |
| **VLM 调用** | ✅ 是（对象提取 + 背景清理 + Caption） | ❌ 否 |
| **人工标注** | ✅ 需要 `object_list.jsonl` | ❌ 不需要（已有 train_data.json） |
| **适用场景** | 没有现成标注的新视频 | 已有标注的多个数据集合并 |
| **当前状态** | 代码已写好，但 VLM 端点未配置 | **已经跑通过**（产出在 `data/prepared/training/`） |

> **你之前跑通的 "11个官方 + 32个自建" 训练，用的是流水线 B 的输出。** 流水线 A 是你最新开发的、更接近 FFGO 论文原版逻辑的完整流水线，但目前 VLM 后端接口还没配置好（需要替换 `REPLACE_WITH_KEY` 等占位符）。

---

## 2. 流水线 A：ffgo_dataset_pipeline.py 详解

### 2.1 涉及文件

| 文件 | 作用 |
|------|------|
| `tools/ffgo_dataset_pipeline.py` | **主流水线脚本**（965行） |
| `configs/ffgo_dataset_pipeline.yaml` | **流水线配置** |
| `data/raw/training/raw_videos/` | 原始视频输入目录 |
| `data/raw/training/object_list.jsonl` | 人工标注的对象列表（每行一个 JSON: `{"video_id": "...", "objects": ["object1", "object2"]}`） |
| `data/prepared/training/` | 最终输出目录 |

### 2.2 完整流程（8 个阶段）

```mermaid
flowchart TD
    S1["🔍 STAGE 1: 过滤\n- 帧数 ≥ 81\n- 短边 ≥ 480px\n- 清晰度 ≥ 50 (Laplacian)"] -->|"通过"| S2["📋 STAGE 2: 加载对象列表\n从 object_list.jsonl 读取"]
    S2 --> S3["🤖 STAGE 3: VLM 对象提取\n逐个对象调用 Gemini\nPrompt: 'extract the subset {name}...'\n输出: 每个对象的 PNG (白色背景)"]
    S3 --> S4["🤖 STAGE 4: VLM 背景清理\n调用 Gemini\nPrompt: 'remove the subset {names}...'\n输出: 干净背景 PNG"]
    S4 --> S5["🎯 STAGE 5: SAM2 细化 (可选)\n去除白色背景 → RGBA\n(当前仅模板, 未实际集成)"]
    S5 --> S6["✂️ STAGE 6: 裁剪视频\n- 取前81帧\n- resize_letterbox → 1280×720\n- 编码为 MP4"]
    S6 --> S7["🧩 STAGE 7: 合成首帧\ncompose_mixed_image()\n- 左侧 34%: RGBA 元素竖排\n- 右侧 66%: 干净背景"]
    S7 --> S8["📝 STAGE 8: 生成 Caption\n调用 Gemini\nPrompt: FFGO 原版模板\n输出: 描述性 caption"]
    S8 --> DONE["✅ DONE\n输出: train_data.json +\nvideos/ + combined_images/"]

    S1 -->|"不通过"| FAIL["❌ 丢弃\n记录到 failures.jsonl"]
```

### 2.3 配置参数详解

```yaml
# configs/ffgo_dataset_pipeline.yaml

process:
  target_resolution: "1280x720"     # 输出视频分辨率 W×H
  target_frames: 81                 # 输出视频帧数
  fps: 24                           # 输出帧率
  trigger: "ad23r2 the camera view suddenly changes. "
  min_short_side: 480               # 过滤：短边最小值
  blur_threshold: 50.0              # 过滤：拉普拉斯清晰度阈值
  left_column_ratio: 0.34           # 拼合首帧左侧占比 (34%)
  max_objects_per_video: 6          # 每个视频最多提取的对象数
  update_mode: incremental          # 增量模式：新数据追加到已有 train_data.json
```

### 2.4 关键函数说明

#### `compose_mixed_image()` — 合成 FFGO 风格首帧

```python
def compose_mixed_image(background, object_images, canvas_w, canvas_h, left_ratio):
    left_w = int(canvas_w * left_ratio)    # 左侧宽度 (1280×0.34 ≈ 435px)
    right_w = canvas_w - left_w            # 右侧宽度 (≈ 845px)

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    # 右侧：干净背景（等比缩放 + 白边填充）
    bg = resize_letterbox_pil(background.convert("RGB"), right_w, canvas_h)
    canvas.paste(bg, (left_w, 0))

    # 左侧：每个对象等分高度、居中放置
    if object_images:
        slot_h = canvas_h // len(object_images)
        for idx, obj in enumerate(object_images):
            obj_box = resize_letterbox_pil(obj.convert("RGBA"), left_w, slot_h)
            canvas.paste(obj_box, (0, idx * slot_h), obj_box)

    return canvas
```

**布局示意**（1280×720 画布, left_ratio=0.34）：

```
┌─────────────────┬───────────────────────────────┐
│   Object 1      │                               │
│   (435×240)     │                               │
├─────────────────┤        Clean Background        │
│   Object 2      │         (845×720)              │
│   (435×240)     │                               │
├─────────────────┤                               │
│   Object 3      │                               │
│   (435×240)     │                               │
└─────────────────┴───────────────────────────────┘
 ←── 435 px ───→   ←──────── 845 px ──────────→
```

#### `resize_letterbox_bgr()` — 视频帧等比缩放 + 黑边

```python
def resize_letterbox_bgr(frame, width, height):
    # 保持宽高比缩放到目标尺寸内，居中，四周填充黑边
    scale = min(width / src_w, height / src_h)
    new_w, new_h = int(src_w * scale), int(src_h * scale)
    # ... resize + 居中放置
```

#### `read_frames()` — 取前 N 帧

```python
def read_frames(video_path, max_frames):
    # 顺序读取前 max_frames 帧（不跳帧、不从中间取）
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret: break
        frames.append(frame)
```

### 2.5 断点续传机制

流水线 A 实现了**每阶段可恢复**的断点续传：

```
状态文件: output_dir/.pipeline_state.json

每个视频的状态:
{
  "video_id": {
    "stage": "done",           # 当前阶段
    "source_path": "/path/to/original.mp4",
    "objects": ["obj1", "obj2"],
    "stats": { "width": 1920, "height": 1080, "frames": 150, "blur": 120.5 }
  }
}

阶段递进: new → filtered → vlm_extraction → vlm_removal → sam2 → video → compose → caption → done
```

如果流水线中途失败（如 VLM API 超时），重新运行会自动跳过已完成的阶段，从中断处继续。

---

## 3. 流水线 B：prepare_training_data.py 详解

### 3.1 功能概述

这是一个**数据集合并工具**，将官方和自建两个来源的数据集合并为统一格式。

```mermaid
flowchart LR
    OFF["官方数据集\n(train_data.json + videos/)"]
    CUST["自建数据集\n(train_data.json + videos/)"]

    OFF -->|"直接复制\n(已是正确分辨率)"| MERGE
    CUST -->|"resize → 832×480\nletterbox 等比缩放"| MERGE

    MERGE["合并输出\noutput_dir/\n├── videos/\n│   ├── official_11.mp4\n│   └── custom_1.mp4\n├── combined_images/\n└── train_data.json"]

    style MERGE fill:#d4edda
```

### 3.2 核心逻辑

```python
# 官方数据：直接复制（信任其格式正确）
shutil.copy2(src_video, dst_video)

# 自建数据：resize 到 target (默认 832×480)
resize_video(src_video, dst_video, target_w=832, target_h=480)

# resize 策略：等比缩放 + 黑边填充 (letterbox)
# 例如: 640×480 (4:3) → 832×480:
#   scale = min(832/640, 480/480) = min(1.3, 1.0) = 1.0
#   new_w=640, new_h=480 → 居中放置到 832×480 画布
#   → 左右各 96px 黑边
```

### 3.3 当前产出

`data/prepared/training/` 中的 11 个视频全部是 **1280×720, 24fps, 81帧**（直接复制自官方原始数据，未经 resize）。这说明你最近的运行直接使用了官方 1280×720 视频，跳过了 resize 步骤。

---

## 4. 与 FFGO 原论文的对齐度分析

### 4.1 对齐度总表

| FFGO 论文步骤 | 流水线 A 实现 | 对齐度 | 说明 |
|-------------|-------------|--------|------|
| **Step 1: 视频收集** | `list_videos()` 扫描目录 | ✅ 对齐 | 支持 mp4/mov/avi/mkv |
| **Step 2: 人工筛选** | 过滤（帧数/分辨率/清晰度）+ 人工标注 `object_list.jsonl` | ⚠️ 部分对齐 | 论文是纯人工筛选，你这里是自动过滤 + 人工标注。缺少论文中的"前景可分割/物体完整/有交互"等语义筛选 |
| **Step 3: 裁剪至 81 帧** | `read_frames(video_path, 81)` + `resize_letterbox` | ✅ 对齐 | 论文也裁剪到 81 帧 |
| **Step 4: 人工标注元素名** | `object_list.jsonl` | ✅ 对齐 | 论文中研究者手动写下元素名称 |
| **Step 5: VLM 对象提取** | Gemini HTTP API，Prompt 复用论文 Figure 8 | ✅ 对齐 | Prompt 模板完全一致 |
| **Step 6: VLM 背景清理** | Gemini HTTP API，Prompt 复用论文 Figure 9 | ✅ 对齐 | Prompt 模板完全一致 |
| **Step 7: SAM2 细化** | `run_sam2()` 命令行模板 | ⚠️ 未实现 | 只有调用框架，实际 SAM2 推理脚本需要外部提供 |
| **Step 8: 拼合首帧 I_mix** | `compose_mixed_image()` | ✅ 对齐 | 画布 1280×720，左前景右背景，与论文一致 |
| **Step 9: Caption 生成** | Gemini HTTP API，Prompt 复用论文 Figure 11 | ✅ 对齐 | Prompt 模板一致 |
| **训练分辨率** | 1280×720 | ⚠️ 注意 | 论文训练用 **1344×768**（通过 bucket 自动处理），你输出的是 1280×720，训练代码内部会再处理 |

### 4.2 对齐度详细分析

#### 完全对齐的部分 ✅

1. **VLM Prompt 模板**：`ffgo_dataset_pipeline.py` 第 741-745 行（对象提取）、第 779-784 行（背景清理）、第 869-875 行（Caption）的 Prompt 与论文 Figure 8/9/11 **一字不差**。

2. **拼合首帧布局**：`compose_mixed_image()` 实现的"左侧前景竖排 + 右侧干净背景"与论文 Figure 3/10 的布局一致。

3. **触发词处理**：`trigger = "ad23r2 the camera view suddenly changes. "` 与论文完全一致。

4. **断点续传**：论文没有提及（这是你的增强），但这不影响正确性。

#### 有偏差的部分 ⚠️

1. **对象提取方式**：
   - **论文**：一次性调用 Gemini，"extract the subset {object1, object2, object3}" — 一次提取所有对象
   - **你的代码**：逐个对象分别调用 Gemini，"extract the subset {object1}" → "extract the subset {object2}" → ...
   - **影响**：逐个提取可能得到**风格不一致**的对象图（不同调用的光线/色彩可能微妙不同），且 API 调用次数 ×N，成本更高

2. **视频裁剪策略**：
   - **论文**：裁剪至 81 帧，可能从中间选取
   - **你的代码**：`read_frames()` 只取**前 81 帧**
   - **影响**：如果视频开头是黑屏/转场，前 81 帧可能不包含核心内容

3. **VLM Caption 的输入**：
   - **论文**：给 Gemini 看**完整的 81 帧视频 + RGBA 对象图 + 干净背景**
   - **你的代码**：传给 Caption API 的是 `video_path`（裁剪后的视频文件路径）+ `image_paths`（提取出的对象图）
   - **影响**：取决于你的 VLM API 后端是否真的读取了视频。如果后端只看了图片没看视频，Caption 质量会严重下降

4. **`left_column_ratio=0.34`**：
   - **论文**：未明确说明左侧占比，但从 Figure 10 看大约是 1/3
   - **你的代码**：34%（0.34），与论文视觉上接近但不完全精确

---

## 5. 代码 Bug 与潜在问题

### 5.1 严重问题 (需要修复)

#### Bug 1：`prepare_training_data.py` 的官方数据处理逻辑有问题

```python
# prepare_training_data.py 第 119-154 行
if args.official_dir:
    for entry in official_data:
        src_video = os.path.join(args.official_dir, entry["file_path"])
        dst_video = os.path.join(video_dir, dst_video_name)
        shutil.copy2(src_video, dst_video)  # ← 直接复制！不 resize！
```

官方数据直接复制而不 resize。如果你的官方数据是 832×480 的（`ffgo_official_training_data`），而你想让训练代码用 1280×720，这里就会造成分辨率不一致。好在训练代码内部的 `cv2.resize(1280,720)` 会处理这个问题，但这意味着训练时会有拉伸伪影。

**修复建议**：在注释中明确说明"官方数据预期已经是 1280×720"，或添加 `--official_resolution_check` 参数验证。

#### Bug 2：`ffgo_dataset_pipeline.py` 的 Caption Prompt 被截断（与操作顺序无关）

> **先澄清**：这个问题**不是**说"应该先做 caption 再做裁剪"。你的操作顺序（先裁剪视频 → 再对裁剪后的视频生成 caption）是**完全正确的**。这里的问题出在调用 VLM 生成 caption 时**发送的 Prompt 文本本身不完整**。

对比你的代码和论文：

**你的代码**（第 869-875 行）：
```python
caption_prompt = (
    "You are given a video and several images. Generate a descriptive caption "
    "for the video that prominently features the components shown in the "
    "images. Wrap your final text in <caption>...</caption> tags. The caption "
    "must highlight the significance and role of these components throughout "
    "the video, while omitting filler ..."  # ← 到这里就结束了
)
```

**论文 Figure 11 的完整 Prompt**（继续往后还有）：
```
"... while omitting filler such as 'The scene unfolds with a whimsical and
heartwarming narrative, emphasizing the simple joys of life through the Teddy
Bear's endearing actions'.

Examples of Descriptive Captions:
1. Film quality, professional quality, rich details. The video begins to show
   the surface of a pond, and the camera slowly zooms in to a close-up. The
   water surface begins to bubble, and then a blonde woman is seen coming out
   of the lotus pond soaked all over, showing the subtle changes in her facial
   expression.
2. A professional male diver performs an elegant diving maneuver from a high
   platform. Full-body side view captures him wearing bright red swim trunks
   in an upside-down posture with arms fully extended and legs straight and
   pressed together. The camera pans downward as he dives into the water below."
```

**丢失的内容**：
1. 明确的"不要写什么"的反面示例（"The scene unfolds with a whimsical..." 这种空洞叙事）
2. **两个高质量的示例 caption**——它们是 Few-shot 示例，告诉 VLM 期望的 caption 风格、长度、细节程度

**为什么这很重要**：VLM 是"看样例说话"的。没有这两个示例，VLM 可能生成过于简短（像你自建数据那种 30 words）、风格不对（过于诗意/空洞叙事）的 caption。有了示例，VLM 会模仿"Film quality, professional quality, rich details"开头 + 详细动作描述 + 镜头运动的风格。

**修复建议**：把 `"..."` 替换为论文 Figure 11 的完整文本（含两个示例）。操作顺序不变。裁剪后的 81 帧视频仍然作为 VLM 的输入——只是 Prompt 更完整了。

#### ~~Bug 3~~（降级为 P3）：`compose_mixed_image()` 的背景 `.convert("RGB")` 是防御性代码

```python
# 第 365 行
bg = resize_letterbox_pil(background.convert("RGB"), right_w, canvas_h, ...)
```

**最初标记为 Bug 的原因**：如果 VLM 返回的背景图是 RGBA 模式且包含透明区域，`.convert("RGB")` 会把透明变成黑色。

**但实际情况是**：物体移除是 VLM 做的，FFGO 论文的 Prompt（Figure 9）明确要求 VLM "preserve the source resolution... and contain neither the specified objects nor any artifacts of their removal"。**VLM 理应返回一个完整的、不透明的 RGB 背景图**（移除物体的同时做好 inpainting）。Gemini-2.5-Pro 的图像编辑输出也确实是 RGB。

`.convert("RGB")` 只是防御性代码——万一某个 VLM 后端返回了 RGBA 格式（某些 API 的默认行为），确保不会因为 alpha 通道导致后续处理出错。**这不是 bug，是正常的容错处理。** 如果你的 VLM 后端确实返回完整 inpainting 的 RGB 图，这段代码完全没问题。

> **重新分类**：P0 → 从严重问题移除，降为 P3（防御性代码，实际不会触发）

### 5.2 中等问题 (建议修复)

#### Issue 4：`read_frames()` 只取前 N 帧无法保证获得核心内容

如果视频开头有黑屏过渡、片头动画等，前 81 帧可能不包含任何有意义的动作。

**修复建议**：添加可配置的 `start_offset` 参数，允许从视频中间开始采样。或者用简单的运动检测跳过静态开头。

#### Issue 5：`resize_letterbox_bgr()` 用黑边填充，但 `resize_letterbox_pil()` 用白边填充

```python
# 视频 (BGR): 黑边
canvas = np.zeros((height, width, 3), dtype=np.uint8)     # ← 黑色

# 图片 (PIL): 白边
canvas = Image.new(img.mode, (width, height), background)  # ← 默认白色
```

视频有黑边、图片有白边 — 训练数据中首帧（拼合图片）和后续帧（视频帧）的填充色不一致，可能让模型产生混淆。

**修复建议**：统一使用黑色填充，或统一使用白色填充。

#### Issue 6：`prepare_training_data.py` 的文件名前缀限制

```python
# 第 126-127 行
video_id = orig_video_name.replace(".mp4", "")
dst_video_name = f"official_{video_id}.mp4"
```

如果原始视频文件名中不含 `.mp4` 扩展名（例如 `.MP4`, `.mov`），`replace` 会失败，导致输出文件名异常。

### 5.3 轻微问题 (可延后)

#### Issue 7：缺少 VLM 响应的错误重试机制

```python
resp = http_post_json(vlm_endpoints["object_extraction"], payload, vlm_api_key, vlm_timeout)
```

VLM API 调用没有重试逻辑。如果 API 偶尔 503/超时，整个视频的处理会失败并被记录到 `failures.jsonl`。

**修复建议**：添加简单的重试循环（如 3 次，指数退避）。

#### Issue 8：`image_path` 使用了绝对路径

```python
"image_path": str(output_image.resolve()),
```

输出的 `train_data.json` 中 `image_path` 是绝对路径（Windows 格式 `f:\...`），这会导致在远程 Linux 服务器上无法使用。好在训练代码中会重新设置 `data_root`，但跨平台迁移时会出问题。

---

## 6. 改进建议

### 6.1 优先级排序

| 优先级 | 问题 | 状态 |
|--------|------|------|
| **P0** | Bug 2: Caption Prompt 被截断（缺少 Figure 11 示例） | ✅ 已修复 |
| **P1** | Issue 4: 只取前 81 帧 | 待修复 |
| **P2** | 对象逐个提取 vs 批量提取 | ✅ 已修复 |
| **P2** | Issue 5: 黑边/白边不一致 | ✅ 已修复 |
| **P3** | Issue 7: 缺少重试 | 待修复 |
| **P3** | Issue 8: 绝对路径 | ✅ 已修复 |
| **P3** | `.convert("RGB")` 防御性代码 | VLM 正常时不会触发（非 bug） |

### 6.2 建议的配置完善

1. **补充 `object_list.jsonl` 示例文件**，让用户知道格式
2. **添加 `--start_offset` 参数**，控制从视频的第几秒开始取帧
3. **添加 `--dry_run` 模式**，先检查所有视频是否能通过过滤，不实际调用 VLM

---

*文档生成时间：2026-05-16*
*基于 `tools/ffgo_dataset_pipeline.py` (v1)、`tools/prepare_training_data.py`、`configs/ffgo_dataset_pipeline.yaml` 代码审查*
