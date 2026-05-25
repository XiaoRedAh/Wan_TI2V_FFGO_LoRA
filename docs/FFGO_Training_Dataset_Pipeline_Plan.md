# FFGO 训练数据构建流水线计划（1:1 还原论文）

目标：把你收集的视频放在一个输入目录中，自动化流水线生成 FFGO 论文风格训练数据（首帧拼合 + 过渡 prompt + 81 帧视频），并输出完整日志与可追踪的元数据。

> 依据：
> - 论文调研：docs/FFGO_Training_Dataset_Construction_Research.md
> - 训练代码解析：docs/FFGO_Training_Code_Deep_Dive.md
> - 官方仓库结构：FFGO-Video-Customization/

---

## 1. 输入/输出与目录约定

### 1.1 输入目录（你只需提供这里）

```
input_videos/
├── raw_videos/                 # 你收集的原始视频
│   ├── vid_0001.mp4
│   ├── vid_0002.mp4
│   └── ...
└── metadata/
    └── video_list.csv          # 可选: 视频来源/标签/备注
```

### 1.2 输出目录（流水线自动生成）

```
data/prepared/training/
├── videos/                     # 统一裁剪/统一帧数的视频
├── combined_images/            # 拼合首帧 (I_mix)
└── train_data.json             # 训练元数据

logs/pipeline_runs/
├── run_YYYYMMDD_HHMM/           # 本次流水线运行日志
│   ├── summary.json             # 统计摘要
│   ├── filter_report.csv        # 筛选结果
│   ├── vlm_calls.jsonl          # VLM 调用记录
│   ├── failures.jsonl           # 异常记录
│   └── samples_preview/         # 视觉抽样结果
```

---

## 2. 流水线整体流程

```mermaid
flowchart TD
  A[输入视频目录
raw_videos] --> B[快速过滤
时长/分辨率/清晰度]
  B --> C[人工标注
元素清单]
  C --> D1[VLM: Object Extraction]
  C --> D2[VLM: Object Removal]
  D1 --> E[SAM2 抠图
RGBA 前景]
  D2 --> F[干净背景]
  E --> G[拼合首帧 I_mix
1280x720]
  F --> G
  G --> H[VLM: Caption 生成]
  H --> I[生成训练样本
(I_mix, C_trans, V_mix)]
  I --> J[输出 train_data.json]
  J --> K[日志与统计汇总]
```

---

## 3. 流水线详细阶段

### Stage 0: 运行配置

- 参数：
  - target_frames = 81
  - target_resolution = 1280x720（论文）
  - trigger = "ad23r2 the camera view suddenly changes. "
- 输出：run_config.json

### Stage 1: 快速过滤（自动）

过滤策略建议：
- 过短视频：少于 81 帧
- 过低分辨率：短边 < 480
- 极端模糊：Laplacian 低于阈值

输出：filter_report.csv
- 字段：video_id, pass/fail, reason, duration, width, height, blur_score

### Stage 2: 人工标注元素

- 为每个视频首帧标注元素名称列表
- 输出标注表：object_list.jsonl

示例：
```json
{"video_id": "vid_0001", "objects": ["man", "cake", "hat"]}
```

### Stage 3: VLM 处理（Gemini 2.5 Pro）

#### 3.1 Object Extraction
Prompt:
```
Given the input image, extract the subset {IDENTIFIED OBJECT}
(i.e., only the specified foreground objects) — return them alone with
no resizing, compression, or background so the output resolution
exactly matches the original image.
```

输出：每个元素的白底图像

#### 3.2 Object Removal
Prompt:
```
Given the input image, remove the subset {IDENTIFIED OBJECTS}
entirely. Return the edited image only — it must preserve the source
resolution (no scaling or compression) and contain neither the specified
objects nor any artifacts of their removal.
```

输出：干净背景

#### 3.3 Caption Generation
Prompt:
```
You are given a video and several images. Generate a descriptive caption
for the video that prominently features the components shown in the
images. Wrap your final text in <caption>...</caption> tags. The caption
must highlight the significance and role of these components throughout
the video, while omitting filler ...
```

输出：caption 文本

### Stage 4: SAM2 精细化抠图

- 目的：去白底，生成 RGBA 前景
- 输出：foregrounds_rgba/

### Stage 5: 首帧拼合 I_mix

- 画布尺寸：1280x720
- 左侧：RGBA 前景竖排
- 右侧：干净背景居中

输出：combined_images/*.png

### Stage 6: 训练样本组装

每条样本：
- file_path: 裁剪后 81 帧视频
- image_path: I_mix
- text: "ad23r2 the camera view suddenly changes. " + caption

输出：train_data.json

---

## 4. 日志与统计要求

每次流水线输出完整记录：

- summary.json
  - 总视频数 / 通过数 / 丢弃数
  - 平均时长、平均分辨率、平均 caption 词数

- vlm_calls.jsonl
  - video_id
  - prompt_type
  - prompt
  - output_path
  - status

- failures.jsonl
  - video_id
  - stage
  - error

- samples_preview/
  - 随机抽样若干组拼合首帧 + caption

---

## 5. 与论文 1:1 对齐点

| 论文流程 | 本流水线阶段 |
|---|---|
| 2205 候选 → 人工筛选 50 | Stage 1 + Stage 2 |
| Gemini Object Extraction | Stage 3.1 |
| Gemini Object Removal | Stage 3.2 |
| SAM2 抠图 | Stage 4 |
| 1280x720 拼合首帧 | Stage 5 |
| Gemini Caption | Stage 3.3 |
| 81 帧视频 | Stage 6 |

---

## 6. 计划落地方式（建议）

- 新建脚本：tools/ffgo_dataset_pipeline.py
- 新建配置：configs/ffgo_dataset_pipeline.yaml
- 日志落地：logs/pipeline_runs/run_YYYYMMDD_HHMM/

---

## 7. 下一步执行清单

1. 确定输入目录（raw_videos）
2. 是否需要自动抽帧预览
3. 是否接入 Gemini API（提供 key）
4. 是否接入 SAM2

如果你确认，我可以直接在 repo 内实现该流水线脚本与配置模板。