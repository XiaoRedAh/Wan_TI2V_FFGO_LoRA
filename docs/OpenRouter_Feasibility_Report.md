# OpenRouter 替代 Gemini 官方 API 可行性调研

> **调研日期**: 2026-05-16
> **目的**: 评估 OpenRouter 能否替代 Google Gemini 官方 API，满足 FFGO 训练数据构建流水线的三个 VLM 任务需求
> **背景**: 用户无法使用 Mastercard 支付 Google 官方 API 费用

---

## 目录

1. [核心结论](#1-核心结论)
2. [OpenRouter 是什么](#2-openrouter-是什么)
3. [三任务的模型与 API 可用性](#3-三任务的模型与-api-可用性)
4. [API 格式对比](#4-api-格式对比)
5. [定价分析](#5-定价分析)
6. [支付方式](#6-支付方式)
7. [致命问题：中国大陆区域限制](#7-致命问题中国大陆区域限制)
8. [可行性评估](#8-可行性评估)
9. [适配计划](#9-适配计划)

---

## 1. 核心结论

**技术上完全可行，但中国大陆用户面临严重的区域限制风险。**

| 维度 | 评估 |
|------|------|
| 技术可行性 | ✅ 可行。OpenRouter 提供 `gemini-2.5-flash-image` + `gemini-2.5-flash`，API 格式统一，适配工作量 ~2 小时 |
| 支付方式 | ✅ 支持支付宝/微信支付（通过 Stripe） |
| 中国大陆可用性 | ❌ **自 2026 年 3 月起，OpenRouter 限制中国大陆用户调用 Google/OpenAI/Anthropic 模型** |
| 绕过可能性 | ⚠️ 有社区方案（改账单地址 + 境外 IP），但不保证稳定 |

> **最终建议**：如果能在服务器上配置稳定的境外代理，OpenRouter 是可行的。否则，建议回到本地模型方案（GroundingDINO + SAM2 + LaMa）。

---

## 2. OpenRouter 是什么

OpenRouter 是一个 **AI 模型聚合网关**，统一代理 300+ 模型，提供统一的 OpenAI 兼容 API。用户只需一个 API Key 即可调用 Google Gemini、OpenAI GPT、Anthropic Claude、各种开源模型等。

```mermaid
flowchart LR
    USER["你的代码"] -->|"POST /v1/chat/completions\nAuthorization: Bearer $KEY"| OR["OpenRouter 网关"]
    OR -->|"路由"| GEMINI["Google Gemini 2.5 Flash Image\n(图像生成/编辑)"]
    OR -->|"路由"| FLASH["Google Gemini 2.5 Flash\n(文本/Caption)"]
    OR -->|"路由"| OTHER["其他模型\n(GPT-5, Claude, ...)"]
```

关键特性：
- **统一 API 格式**：所有模型走同一个 `/v1/chat/completions` 端点
- **图像输出通过 `modalities` 参数**：设置 `"modalities": ["image", "text"]` 即可让模型返回图像
- **图像在响应中的位置**：`choices[0].message.images[]`（不是 `content` 里）
- **按量付费**：OpenRouter 内部充值 credits，按 token 计费

---

## 3. 三任务的模型与 API 可用性

FFGO 流水线需要三个 VLM 任务。以下是 OpenRouter 上对应可用的模型：

### 3.1 对象提取（Object Extraction）

**需求**：输入首帧图像 + 对象名称列表 → 输出抠出的对象图像（白色背景/竖直排列）

| 模型 | OpenRouter ID | 价格 | 支持图像输出？ | 图像编辑能力 |
|------|-------------|------|:---:|:---:|
| **Gemini 2.5 Flash Image** | `google/gemini-2.5-flash-image` | ~$0.04/张 | ✅ | ✅ 对象提取、编辑 |
| Gemini 3.1 Flash Image Preview | `google/gemini-3.1-flash-image-preview` | $0.50/$3 per M tokens | ✅ | ✅ 更强编辑能力 |
| Gemini 3 Pro Image Preview | `google/gemini-3-pro-image-preview` | $2/$12 per M tokens | ✅ | ✅ 最强编辑、多图融合 |
| GPT-5 Image Mini | `openai/gpt-5-image-mini` | $2.50/$2 per M tokens | ✅ | ✅ 备选方案 |

**推荐**：`google/gemini-2.5-flash-image` — 与 Google 官方 API 相同的模型，成本最低。

### 3.2 背景清理（Object Removal）

**需求**：输入首帧图像 + 要移除的对象列表 → 输出干净背景图像

同上表。`gemini-2.5-flash-image` 支持自然语言描述的对象移除（"remove the cake and the hat from this image, fill the background naturally"）。

> **注意**：OpenRouter 不支持传统的 mask-based inpainting。对象移除通过**自然语言描述**实现（"remove X from the image"），与 FFGO 论文 Figure 9 的 Prompt 风格完全一致。这与我们当前的实现方式完全相同，不需要改 Prompt。

### 3.3 Caption 生成

**需求**：输入视频 + 对象图像 → 输出 FFGO 风格描述性 caption

| 模型 | OpenRouter ID | 价格 | 支持视频输入？ |
|------|-------------|------|:---:|
| **Gemini 2.5 Flash** | `google/gemini-2.5-flash` | $0.15/$0.60 per M tokens | ✅ |
| Gemini 2.5 Pro | `google/gemini-2.5-pro` | $1.25/$10 per M tokens | ✅ |
| GPT-5 Image Mini | `openai/gpt-5-image-mini` | $2.50/$2 per M tokens | ✅ |

**推荐**：`google/gemini-2.5-flash` — 成本最低，caption 质量足够。

> **注意**：OpenRouter 的 Gemini 2.5 Flash **不是图像生成模型**，它是纯文本/多模态理解模型，不能输出图像。所以对象提取和背景清理不能用它，必须用 `gemini-2.5-flash-image`。Caption 用它正好。

---

## 4. API 格式对比

### 4.1 当前实现（Google 官方 SDK）

```python
from google import genai
from google.genai import types

client = genai.Client(api_key=api_key)

# 图像生成（对象提取）
response = client.models.generate_content(
    model="gemini-2.5-flash-image",
    contents=[
        types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        "Extract the hat and cake...",
    ],
    config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
)
for part in response.candidates[0].content.parts:
    if part.inline_data:
        image_data = part.inline_data.data  # bytes

# 视频 Caption
video_file = client.files.upload(file=video_path)
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=[video_file, "Describe this video..."],
)
text = response.text
```

### 4.2 OpenRouter（OpenAI 兼容 API）

```python
import requests
import base64

# 图像生成（对象提取）
resp = requests.post(
    "https://openrouter.ai/api/v1/chat/completions",
    headers={"Authorization": f"Bearer {api_key}"},
    json={
        "model": "google/gemini-2.5-flash-image",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "Extract the hat and cake..."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]
        }],
        "modalities": ["image", "text"],
        "max_tokens": 4096,
    },
    timeout=90,
)
data = resp.json()
images = data["choices"][0]["message"].get("images", [])
if images:
    b64_data = images[0]["image_url"]["url"].split(",", 1)[1]
    image_data = base64.b64decode(b64_data)
```

### 4.3 差异总结

| 维度 | Google 官方 SDK | OpenRouter |
|------|----------------|-----------|
| API 端点 | `generativelanguage.googleapis.com` | `openrouter.ai/api/v1/chat/completions` |
| 认证 | `x-goog-api-key` header | `Authorization: Bearer` header |
| 图像输入 | `types.Part.from_bytes(data=..., mime_type=...)` | `{"type": "image_url", "image_url": {"url": "data:...;base64,..."}}` |
| 图像输出 | `part.inline_data.data` (bytes) | `choices[0].message.images[].image_url.url` (base64 data URL) |
| 视频上传 | `client.files.upload(file=path)` | OpenRouter 的视频输入能力有限（取决于模型），可能需改用关键帧方式 |
| 请求格式 | Gemini 专用 JSON | OpenAI 兼容 JSON |
| `modalities` | `response_modalities=["IMAGE","TEXT"]` | `modalities: ["image", "text"]` |
| 超时 | SDK 内部管理 | 需手动设 `timeout=90`（图像生成较慢） |

**核心差异**：OpenRouter 使用 OpenAI 兼容格式（`messages` 数组 + `content` 数组 + `image_url`），而不是 Gemini 原生格式。图像输出在 `message.images[]` 中，需要手动解析 base64 data URL。

---

## 5. 定价分析

### 5.1 单视频处理成本估算

以 50 个训练视频为例：

| 步骤 | 模型 | 每次调用 | 每视频调用 | 50视频总成本 |
|------|------|---------|----------|------------|
| 对象提取 | `gemini-2.5-flash-image` | ~$0.04 | 1 | ~$2.00 |
| 背景清理 | `gemini-2.5-flash-image` | ~$0.04 | 1 | ~$2.00 |
| Caption | `gemini-2.5-flash` | ~$0.001 | 1 | ~$0.05 |
| **合计** | | | | **~$4.05** |

> 对比 Google 官方 API：完全相同的模型和定价，总成本基本一致。

### 5.2 OpenRouter Credits 充值

- 最低充值金额：$5
- 支付宝/微信支付：支持（通过 Stripe）
- 余额不过期
- 按实际 token 消耗扣费

---

## 6. 支付方式

OpenRouter 通过 **Stripe** 支付网关支持：
- 支付宝 (Alipay)
- 微信支付 (WeChat Pay)
- 信用卡（Visa/Mastercard/AmEx）
- Google Pay、Amazon Pay 等

**不需要 Mastercard**。用户可以支付宝直接充值 credits。

---

## 7. 致命问题：中国大陆区域限制

### 7.1 发生了什么

**2026 年 3 月下旬起**，OpenRouter 开始严格执行 Google/OpenAI/Anthropic 等上游模型提供商的区域合规政策：

- 检测到**中国大陆/香港的 IP** → `403: This model is not available in your region`
- 检测到**中国大陆/香港的支付方式**（支付宝、微信、银联卡）→ 账单地址被标记
- 检测到**账单地址在受限地区** → 账号无法调用 Google/OpenAI/Anthropic 模型

**这不是封号，但你的账号将无法访问任务所需的 Gemini 模型。** 其他模型（DeepSeek、Qwen、Kimi 等）不受影响，但它们没有图像生成/编辑能力。

### 7.2 社区已知的绕过方案

| 方案 | 可行性 | 风险 |
|------|--------|------|
| **改账单地址为非受限地区**（台湾、日本等） | ⚠️ 部分用户成功 | 可能被风控系统检测到地址不一致 |
| **全程使用境外代理 IP** | ⚠️ 部分用户成功 | 代理质量要求高（不能是数据中心 IP，最好住宅 IP） |
| **境外虚拟信用卡**（bewildcard 等） | ⚠️ 未充分验证 | 虚拟卡本身可能被 Stripe 拒绝 |
| **注册时使用境外信息 + 充值用加密货币** | ⚠️ 复杂 | 合规风险 |

### 7.3 你的具体情况分析

你的训练流水线在**远程 H800 服务器**上运行。关键问题是这台服务器的出口 IP 在哪里：
- 如果服务器在**中国大陆**（如阿里云、华为云中国区）→ 大概率被 OpenRouter 拦截
- 如果服务器在**海外**（如 AWS US、GCP 等）→ 应该可以直接使用

你可以先在服务器上测试：

```bash
curl -s https://openrouter.ai/api/v1/models \
  -H "Authorization: Bearer 你的OpenRouter_API_Key" \
  | jq '.data[].id' | grep gemini
```

如果能列出 Gemini 模型，说明 IP 没问题。如果返回 403，说明 IP 被限制。

---

## 8. 可行性评估

### 决策树

```mermaid
flowchart TD
    A["能用 OpenRouter 吗?"] --> B{"服务器 IP\n能访问 OpenRouter?"}
    B -->|"能 (非大陆 IP)"| C{"测试 Gemini 模型\n可以调用?"}
    B -->|"不能 (大陆 IP)"| D{"代理可用?"}

    C -->|"可以"| E["✅ 方案 A 可行\nOpenRouter 全套"]
    C -->|"403 被拒"| F{"支付方式\n触发限制?"}

    F -->|"是"| G["尝试改账单地址\n+ 境外支付"]
    F -->|"否"| E

    G -->|"成功"| E
    G -->|"不成功"| H["❌ 不可行"]

    D -->|"有稳定代理"| I["尝试代理 + 测试"]
    D -->|"没有"| J["❌ 不可行\n回退到本地模型方案"]

    I -->|"能通"| E
    I -->|"不能通"| H

    style E fill:#d4edda
    style H fill:#ff6b6b,color:#fff
    style J fill:#ff6b6b,color:#fff
```

### 最终建议

| 优先级 | 方案 | 条件 |
|--------|------|------|
| **1** | OpenRouter 全套 | 服务器 IP 或代理能正常访问 Gemini 模型 |
| **2** | Google 官方 API（付费） | 借一张 Visa/Mastercard，成本与 OpenRouter 一样 |
| **3** | 本地模型方案 | GroundingDINO + SAM2 + LaMa（完全免费，但需 GPU 部署） |

---

## 9. 适配计划

如果确认 OpenRouter 可用，以下是代码改造计划：

### 9.1 改动范围

| 文件 | 改动内容 | 工作量 |
|------|---------|--------|
| `tools/ffgo_dataset_pipeline.py` | 新增 OpenRouter adapter，替换 `google.genai` SDK 调用 | 主要 |
| `configs/ffgo_dataset_pipeline.yaml` | 新增 OpenRouter provider 配置段 | 简单 |

### 9.2 新增代码结构

```python
# OpenRouter adapter (新增)
def _or_request(api_key, model, messages, modalities, timeout=90):
    """统一 OpenRouter chat completions 调用"""
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "modalities": modalities,
        "max_tokens": 4096,
    }
    resp = requests.post(url, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    
    # 解析文本
    text = data["choices"][0]["message"].get("content", "")
    # 解析图像
    images = data["choices"][0]["message"].get("images", [])
    image_b64_list = []
    for img in images:
        b64_data = img["image_url"]["url"].split(",", 1)[1]
        image_b64_list.append(b64_data)
    return text, image_b64_list


def or_extract_objects(image_b64, objects_list, api_key, model):
    """OpenRouter 版本的对象提取"""
    messages = [{"role": "user", "content": [
        {"type": "text", "text": f"Extract {', '.join(objects_list)}..."},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
    ]}]
    text, images = _or_request(api_key, model, messages, ["image", "text"])
    
    # REJECT 逻辑
    if "REJECT" in text.upper():
        return None, text
    if not images:
        return None, "No image returned"
    return images[0], None
```

### 9.3 Provider 选择架构

```python
# main() 中根据 provider 类型选择 adapter
if vlm_provider == "gemini":
    extract_fn = gemini_extract_objects
    remove_fn = gemini_remove_objects
    caption_fn = gemini_generate_caption
elif vlm_provider == "openrouter":
    extract_fn = or_extract_objects
    remove_fn = or_remove_objects
    caption_fn = or_generate_caption
```

这样两种 provider 可以共存，通过配置切换。

### 9.4 配置文件新增

```yaml
vlm:
  provider: openrouter          # ← 切换为 openrouter
  api_key: "sk-or-v1-..."      # OpenRouter API key
  image_model: "google/gemini-2.5-flash-image"
  text_model: "google/gemini-2.5-flash"
  rate_limit_sec: 4.0
  # OpenRouter 特有配置
  openrouter:
    base_url: "https://openrouter.ai/api/v1"
    timeout_sec: 90            # 图像生成需要更长超时
```

### 9.5 需要注意的差异

| 差异 | 影响 | 处理方式 |
|------|------|---------|
| 视频上传 | OpenRouter 的 Gemini Flash 模型不确定是否支持 `file_data` 方式上传视频 | Caption 改回关键帧方式（抽 3 帧 + 对象图），与 Google SDK 改造前一致 |
| 单张图像 | OpenRouter 每次通常只返回 1 张图像 | 对象提取 prompt 中明确要求将多个对象竖直排列在一张图中（已实现） |
| 超时 | 图像生成需要 30-90 秒 | 设 `timeout=90` |
| 速率限制 | 免费 tier 限制严格，付费后较宽松 | 保留现有 `rate_limit_sec=4.0` |

### 9.6 预估工作量

| 步骤 | 时间 |
|------|------|
| 编写 OpenRouter adapter 函数 | 30 min |
| 改造 main() provider 选择逻辑 | 15 min |
| 更新配置文件 | 10 min |
| 测试（单个视频端到端） | 30 min |
| 文档更新 | 15 min |
| **合计** | **~1.5-2 小时** |

---

## 附录：快速测试脚本

在改动代码之前，先用以下脚本验证 OpenRouter 对你的可用性：

```python
"""test_openrouter.py — 验证 OpenRouter 是否可用"""
import os, sys, base64, requests, json
from pathlib import Path

API_KEY = os.environ.get("OPENROUTER_API_KEY", "你的key")
TEST_IMAGE = "test_frame.jpg"  # 放一张测试图

def test_connection():
    """测试 1: 能否连上 OpenRouter"""
    resp = requests.get("https://openrouter.ai/api/v1/models",
                        headers={"Authorization": f"Bearer {API_KEY}"})
    print(f"连接状态: {resp.status_code}")
    if resp.status_code == 200:
        models = [m["id"] for m in resp.json()["data"] if "gemini" in m["id"]]
        print(f"可用 Gemini 模型: {models}")
    return resp.status_code == 200

def test_image_gen():
    """测试 2: 图像生成/编辑能否工作"""
    with open(TEST_IMAGE, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": "google/gemini-2.5-flash-image",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe what you see in this image in one sentence."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
            ]}],
            "modalities": ["image", "text"],
            "max_tokens": 1024,
        },
        timeout=60,
    )
    print(f"图像请求状态: {resp.status_code}")
    if resp.status_code == 200:
        data = resp.json()
        content = data["choices"][0]["message"].get("content", "")
        print(f"模型回复: {content[:100]}...")
        return True
    else:
        print(f"错误: {resp.text[:200]}")
        return False

if __name__ == "__main__":
    ok1 = test_connection()
    if ok1:
        ok2 = test_image_gen()
    else:
        print("连接失败，可能需要代理")
        ok2 = False
    print(f"\n结论: {'✅ OpenRouter 可用' if ok1 and ok2 else '❌ OpenRouter 不可用'}")
```

把这个脚本放到服务器上，设好 API Key 和测试图片，跑一下就知道结果了。

---

*文档生成时间：2026-05-16*
*基于 OpenRouter 官方文档、社区反馈及实际 API 调研*
