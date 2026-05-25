#!/usr/bin/env python3
"""
End-to-end FFGO training dataset pipeline.

This script follows the paper-aligned pipeline with explicit logs:
- filter videos
- load manual object list
- (optional) VLM extraction/removal + caption
- (optional) SAM2 foreground RGBA
- compose mixed first frame
- export 81-frame videos and train_data.json
"""

import argparse
import base64
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import requests


def load_yaml(path):
    # 读取 YAML 配置（用于流水线参数）
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required for this script. Install with: pip install pyyaml") from exc

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# =============================================================================
# Gemini 官方 SDK 适配层
# =============================================================================
# pip install google-genai

_GEMINI_CLIENT = None
_GEMINI_LAST_CALL = 0.0  # 速率限制用


def _get_gemini_client(api_key):
    """延迟初始化 Gemini 客户端（单例）。"""
    global _GEMINI_CLIENT
    if _GEMINI_CLIENT is None:
        from google import genai
        _GEMINI_CLIENT = genai.Client(api_key=api_key)
    return _GEMINI_CLIENT


def _gemini_rate_limit():
    """Gemini SDK 速率限制，间隔由 _rate_limit_sec 控制。"""
    global _GEMINI_LAST_CALL
    now = time.time()
    elapsed = now - _GEMINI_LAST_CALL
    if elapsed < _rate_limit_sec:
        time.sleep(_rate_limit_sec - elapsed)
    _GEMINI_LAST_CALL = time.time()


def gemini_extract_objects(image_b64, objects_list, api_key, model):
    """
    FFGO 论文做法：对每个对象分别调用 Gemini，每次返回一张独立的对象图。
    返回 (list_of_base64_images, reject_reason)。
    """
    from google import genai
    from google.genai import types

    client = _get_gemini_client(api_key)
    results = []
    for obj_name in objects_list:
        prompt = _build_extraction_prompt(obj_name)
        _gemini_rate_limit()
        response = client.models.generate_content(
            model=model,
            contents=[
                types.Part.from_bytes(data=base64.b64decode(image_b64), mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
        )
        reject_reason = None
        obj_b64 = None
        for part in response.candidates[0].content.parts:
            if part.text and "REJECT" in part.text:
                reject_reason = part.text.strip()
            if part.inline_data and part.inline_data.mime_type.startswith("image/"):
                obj_b64 = base64.b64encode(part.inline_data.data).decode()
        if reject_reason:
            return None, reject_reason
        if not obj_b64:
            return None, f"Gemini returned no image for: {obj_name}"
        results.append(obj_b64)
    return results, None


def gemini_remove_objects(image_b64, objects_list, api_key, model):
    """
    SDK 调用 Gemini 图像编辑模型，移除所有指定对象并返回干净背景（base64）。
    """
    from google import genai
    from google.genai import types

    client = _get_gemini_client(api_key)
    objects_str = ", ".join(objects_list)
    prompt = (
        f"Given the input image, remove the subset {{{objects_str}}} "
        f"entirely. Return the edited image only — it must preserve the "
        f"source resolution (no scaling or compression) and contain "
        f"neither the specified objects nor any artifacts of their removal."
    )

    _gemini_rate_limit()
    response = client.models.generate_content(
        model=model,
        contents=[
            types.Part.from_bytes(data=base64.b64decode(image_b64), mime_type="image/png"),
            prompt,
        ],
        config=types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
    )

    for part in response.candidates[0].content.parts:
        if part.inline_data and part.inline_data.mime_type.startswith("image/"):
            return base64.b64encode(part.inline_data.data).decode(), None
    return None, "Gemini returned no image for object removal"


def gemini_generate_caption(video_path, image_paths, objects_list, api_key, model):
    """
    SDK 调用 Gemini，上传视频文件 + 对象图，生成 FFGO 风格描述性 caption。
    """
    from google import genai
    from google.genai import types

    client = _get_gemini_client(api_key)

    _gemini_rate_limit()
    video_file = client.files.upload(file=str(video_path))

    # 组装 parts: 视频 + system prompt + 对象图
    contents = [video_file, _build_caption_system_prompt()]
    for img_path in image_paths:
        if Path(img_path).exists():
            with open(img_path, "rb") as f:
                contents.append(
                    types.Part.from_bytes(data=f.read(), mime_type="image/png")
                )

    _gemini_rate_limit()
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=types.GenerateContentConfig(response_modalities=["TEXT"]),
    )

    text = response.text.strip() if response.text else ""
    if not text:
        return None, "Gemini returned no caption text"
    return text, None


# =============================================================================
# OpenRouter API 适配层
# =============================================================================
_OR_BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
_OR_LAST_CALL = 0.0


def _or_request(api_key, model, messages, modalities, timeout=90, max_tokens=4096):
    """OpenRouter chat completions 统一调用，(text, image_b64_list)。"""
    global _OR_LAST_CALL
    now = time.time()
    elapsed = now - _OR_LAST_CALL
    if elapsed < _rate_limit_sec:
        time.sleep(_rate_limit_sec - elapsed)
    _OR_LAST_CALL = time.time()

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if modalities:
        payload["modalities"] = modalities

    resp = requests.post(_OR_BASE_URL, json=payload, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    text = data["choices"][0]["message"].get("content", "") or ""
    images = data["choices"][0]["message"].get("images", [])
    image_b64_list = []
    for img in images:
        url = img.get("image_url", {}).get("url", "")
        if url and "," in url:
            image_b64_list.append(url.split(",", 1)[1])
    return text, image_b64_list


def or_extract_objects(image_b64, objects_list, api_key, model):
    """OpenRouter 版本：对每个对象分别调用，每次返回独立对象图。"""
    results = []
    for obj_name in objects_list:
        prompt = _build_extraction_prompt(obj_name)
        text, images = _or_request(
            api_key=api_key, model=model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
            ]}],
            modalities=["image", "text"],
        )
        if "REJECT" in text.upper():
            return None, text.strip()
        if not images:
            return None, f"OpenRouter returned no image for: {obj_name}"
        results.append(images[0])
    return results, None


def or_remove_objects(image_b64, objects_list, api_key, model):
    """OpenRouter 版本：背景清理 → (背景图base64, error)。"""
    objects_str = ", ".join(objects_list)
    prompt = (
        f"Given the input image, remove the subset {{{objects_str}}} "
        f"entirely. Return the edited image only — it must preserve the "
        f"source resolution (no scaling or compression) and contain "
        f"neither the specified objects nor any artifacts of their removal."
    )
    text, images = _or_request(
        api_key=api_key, model=model,
        messages=[{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}},
        ]}],
        modalities=["image", "text"],
    )
    if not images:
        return None, "OpenRouter returned no image for removal"
    return images[0], None


def or_generate_caption(video_path, image_paths, objects_list, api_key, model):
    """OpenRouter 版本：Caption 生成（抽关键帧 + 对象图 → 文本）。"""
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    key_indices = [0, total_frames // 2, total_frames - 1] if total_frames >= 3 else [0]
    key_frame_parts = []
    for idx in key_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            b64 = base64.b64encode(buf).decode()
            key_frame_parts.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    cap.release()

    system_prompt = _build_caption_system_prompt()

    # 用户消息：关键帧 + 对象图
    user_content = key_frame_parts[:]
    for img_path in image_paths:
        if Path(img_path).exists():
            img = Image.open(img_path)
            user_content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_to_base64(img)}"}})
    user_content.append({"type": "text", "text": "Generate the descriptive caption for this video, following the instructions above. Wrap the caption in <caption>...</caption> tags."})

    text, _ = _or_request(
        api_key=api_key, model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        modalities=["text"],
        max_tokens=2048,  # 长 caption 需要更多输出 token
    )
    if not text:
        return None, "OpenRouter returned no caption text"
    return text, None


def _build_extraction_prompt(object_name):
    """FFGO 论文 Figure 8 改编：显式要求纯白底，避免棋盘格。"""
    return (
        f"Given the input image, extract the subset {object_name} "
        f"(i.e., only the specified foreground objects). Place it centered "
        f"on a completely solid uniform white background (RGB 255,255,255 "
        f"— pure white, no pattern, no texture, no grid, no checkerboard). "
        f"Do not resize or compress the object itself."
    )


def _build_caption_system_prompt():
    """构建 FFGO 风格 caption 的 system prompt（两 provider 共用）。"""
    return (
        "You are an expert video captioner for AI training data. "
        "Your task is to produce highly detailed, descriptive captions "
        "for product demonstration and human-object interaction videos.\n\n"
        "CRITICAL REQUIREMENTS:\n"
        "- Write 100-200 words. Be thorough — describe every action, "
        "every object, every camera movement in detail.\n"
        "- Begin every caption with: "
        "\"Film quality, professional quality, rich details.\"\n"
        "- Describe the sequence of actions step by step. What happens "
        "first? What happens next? How does the video end?\n"
        "- Describe camera movements (static, panning, zooming, etc.).\n"
        "- Describe the appearance of key objects: color, material, "
        "shape, size, texture, any notable features.\n"
        "- Describe the setting/background in detail.\n"
        "- Describe people: what they wear, their posture, expressions, "
        "how they interact with objects.\n"
        "- Prominently feature the components shown in the provided "
        "reference images — mention them by their visual characteristics.\n"
        "- DO NOT summarize the video in one sentence. DO NOT write "
        "anything shorter than 100 words.\n"
        "- DO NOT use vague filler like \"The scene unfolds with a "
        "whimsical and heartwarming narrative\".\n"
        "- Write in present tense, third person.\n"
        "- Wrap the final caption in <caption>...</caption> tags.\n\n"
        "REFERENCE EXAMPLES (match this level of detail):\n\n"
        "<caption>Film quality, professional quality, rich details. "
        "The video begins to show the surface of a pond, and the camera "
        "slowly zooms in to a close-up. The water surface begins to "
        "bubble, and then a blonde woman is seen coming out of the lotus "
        "pond soaked all over, showing the subtle changes in her facial "
        "expression.</caption>\n\n"
        "<caption>Film quality, professional quality, rich details. "
        "A professional male diver performs an elegant diving maneuver "
        "from a high platform. Full-body side view captures him wearing "
        "bright red swim trunks in an upside-down posture with arms fully "
        "extended and legs straight and pressed together. The camera pans "
        "downward as he dives into the water below.</caption>\n\n"
        "<caption>Film quality, professional quality, rich details. "
        "A fascinating demonstration of robotic dexterity unfolds, "
        "showcasing two advanced robot hands equipped with intricate "
        "mechanisms and green-tipped fingers. The focal point is a mallet, "
        "resting on a small metal table, and its interaction with these "
        "robotic hands. Initially, the hands reach towards the mallet, "
        "poised to grasp it with precision. One of the robotic hands then "
        "carefully picks up the mallet, highlighting the fine motor "
        "control achieved by the advanced engineering, and the other hand "
        "stays still and watches. The scene emphasizes the potential of "
        "these robotic systems in tasks requiring both strength and "
        "delicate manipulation.</caption>"
    )


# 全局速率限制间隔（秒），在 main 中根据配置设置
_rate_limit_sec = 4.0


def image_to_base64(img):
    # 把 PIL 图片编码成 base64 传给 VLM
    from io import BytesIO

    buffer = BytesIO()
    img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def save_base64_image(b64_str, output_path):
    # 将 base64 图片落盘
    data = base64.b64decode(b64_str)
    ensure_dir(Path(output_path).parent)
    with open(output_path, "wb") as f:
        f.write(data)


def extract_caption_text(text):
    # 提取 <caption>...</caption> 内的内容，容错无标签
    if not text:
        return ""
    if "<caption>" in text and "</caption>" in text:
        start = text.find("<caption>") + len("<caption>")
        end = text.find("</caption>")
        return text[start:end].strip()
    return text.strip()


def load_image_from_response(resp, output_path):
    # 兼容多种 VLM 返回格式：base64 / 本地路径 / URL
    if "image_base64" in resp:
        save_base64_image(resp["image_base64"], output_path)
        return Image.open(output_path)
    if "image_b64" in resp:
        save_base64_image(resp["image_b64"], output_path)
        return Image.open(output_path)
    if "image_path" in resp:
        src = Path(resp["image_path"])
        if not src.exists():
            raise RuntimeError(f"VLM response image_path not found: {src}")
        ensure_dir(Path(output_path).parent)
        shutil.copy2(src, output_path)
        return Image.open(output_path)
    if "image_url" in resp:
        ensure_dir(Path(output_path).parent)
        response = requests.get(resp["image_url"], timeout=120)
        response.raise_for_status()
        with open(output_path, "wb") as f:
            f.write(response.content)
        return Image.open(output_path)
    raise RuntimeError("VLM response missing image fields (image_base64/image_b64/image_path/image_url)")


def run_sam2(command_template, input_image, output_rgba):
    # 调用 SAM2 命令行，生成 RGBA 前景
    if not command_template:
        raise RuntimeError("sam2.command_template is required when sam2.enabled is true")
    command = command_template.format(input_image=str(input_image), output_rgba=str(output_rgba))
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"SAM2 command failed: {result.stderr.strip()}")
    if not Path(output_rgba).exists():
        raise RuntimeError(f"SAM2 output not found: {output_rgba}")


def ensure_dir(path):
    # 目录不存在就创建
    Path(path).mkdir(parents=True, exist_ok=True)


def write_json(path, data):
    # 写 JSON（保持 UTF-8）
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def write_jsonl(path, rows):
    # 覆盖写 JSONL
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    # 追加写 JSONL
    ensure_dir(Path(path).parent)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def list_videos(raw_dir):
    # 扫描视频文件
    exts = {".mp4", ".mov", ".avi", ".mkv"}
    return [p for p in Path(raw_dir).glob("**/*") if p.suffix.lower() in exts]


def rename_videos_sequential(raw_dir, videos, prefix="video_", digits=6, extra_existing_numbers=None):
    # 只给新文件继续编号，已编号文件保持不变
    sorted_videos = sorted(videos, key=lambda p: str(p))
    existing_numbers = []
    if extra_existing_numbers:
        existing_numbers.extend(extra_existing_numbers)
    for path in sorted_videos:
        stem = path.stem
        if stem.startswith(prefix):
            suffix = stem[len(prefix):]
            if suffix.isdigit():
                existing_numbers.append(int(suffix))
    next_index = (max(existing_numbers) + 1) if existing_numbers else 1

    rename_plan = []
    for path in sorted_videos:
        stem = path.stem
        if stem.startswith(prefix) and stem[len(prefix):].isdigit():
            new_path = path
        else:
            new_name = f"{prefix}{next_index:0{digits}d}{path.suffix.lower()}"
            next_index += 1
            new_path = path.with_name(new_name)
        rename_plan.append((path, new_path))

    # 先改成临时名，避免重名冲突
    temp_plan = []
    for src, dst in rename_plan:
        if src == dst:
            continue
        temp_path = src.with_name(f".__renaming__{src.name}")
        src.rename(temp_path)
        temp_plan.append((temp_path, dst, src.stem))

    rename_map = {}
    for temp_path, final_path, original_stem in temp_plan:
        if final_path.exists():
            final_path.unlink()
        temp_path.rename(final_path)
        rename_map[str(final_path)] = original_stem

    # 保持未改名的文件也记录原始名
    for src, dst in rename_plan:
        if str(dst) not in rename_map:
            rename_map[str(dst)] = src.stem

    return [p for _, p in rename_plan], rename_map
    


def update_object_list_jsonl(path, rename_map, backup_path=None):
    # 根据重命名映射更新 object_list.jsonl 的 video_id
    if not path or not Path(path).exists():
        return False

    # 原始文件名 -> 新文件名（去掉扩展名）
    old_to_new = {}
    for new_path, original_stem in rename_map.items():
        new_stem = Path(new_path).stem
        old_to_new[original_stem] = new_stem

    changed = False
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw.strip():
                lines.append(raw)
                continue
            try:
                item = json.loads(raw)
            except json.JSONDecodeError:
                lines.append(raw)
                continue

            video_id = item.get("video_id")
            if video_id in old_to_new:
                item["video_id"] = old_to_new[video_id]
                changed = True
                lines.append(json.dumps(item, ensure_ascii=False))
            else:
                lines.append(raw)

    if not changed:
        return False

    if backup_path:
        ensure_dir(Path(backup_path).parent)
        shutil.copy2(path, backup_path)

    with open(path, "w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    return True


def read_first_frame(video_path):
    # 读取首帧用于质量检测/背景图
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    return frame


def blur_score(frame):
    # 拉普拉斯方差作为清晰度指标
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def video_info(video_path):
    # 读取视频基本信息
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return width, height, frames, fps


def load_object_list(path):
    # 读取人工标注的对象列表
    if not path or not Path(path).exists():
        return {}
    mapping = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            video_id = item.get("video_id")
            objects = item.get("objects", [])
            if video_id:
                mapping[video_id] = objects
    return mapping


def resize_letterbox_bgr(frame, width, height):
    # 视频帧缩放到目标尺寸，保持长宽比并填充灰边
    # 使用中灰填充（值 128），与首帧图片的白底（255）和 Normalize 后的 0 均值对齐
    src_h, src_w = frame.shape[:2]
    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    pad_left = (width - new_w) // 2
    pad_top = (height - new_h) // 2

    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    canvas = np.full((height, width, 3), 128, dtype=np.uint8)
    canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
    return canvas


def resize_letterbox_pil(img, width, height, background=(255, 255, 255, 0)):
    # 图片缩放到目标尺寸，保持长宽比并填充背景色
    ratio = min(width / img.width, height / img.height)
    new_w = max(1, int(img.width * ratio))
    new_h = max(1, int(img.height * ratio))
    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new(img.mode, (width, height), background)
    px = (width - new_w) // 2
    py = (height - new_h) // 2
    canvas.paste(resized, (px, py))
    return canvas


def read_frames(video_path, max_frames):
    # 顺序读取前 N 帧
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def write_video(frames, output_path, fps):
    # 写出裁剪后视频
    if not frames:
        raise RuntimeError("No frames to write")
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    for frame in frames:
        writer.write(frame)
    writer.release()




def normalize_trigger(trigger):
    # 触发词尾部确保有空格
    if not trigger.endswith(" "):
        return trigger + " "
    return trigger


def compose_mixed_image(background, object_images, canvas_w, canvas_h, left_ratio):
    # 合成首帧：左侧前景竖排 + 右侧背景
    left_w = int(canvas_w * left_ratio)
    right_w = canvas_w - left_w

    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    bg = resize_letterbox_pil(background.convert("RGB"), right_w, canvas_h, background=(255, 255, 255))
    canvas.paste(bg, (left_w, 0))

    if object_images:
        slot_h = canvas_h // len(object_images)
        for idx, obj in enumerate(object_images):
            slot_y = idx * slot_h
            obj_box = resize_letterbox_pil(obj.convert("RGBA"), left_w, slot_h, background=(255, 255, 255, 0))
            canvas.paste(obj_box, (0, slot_y), obj_box)

    return canvas


def read_json(path, default=None):
    # 读取 JSON（不存在则返回默认值）
    if not Path(path).exists():
        return default if default is not None else {}
    # 兼容 UTF-8 BOM
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def load_state(state_path):
    # 加载断点续传状态
    state = read_json(state_path, default={"version": 1, "videos": {}})
    if "videos" not in state:
        state["videos"] = {}
    return state


def save_state(state_path, state):
    # 保存断点续传状态
    write_json(state_path, state)


def stage_index(stage, stage_list):
    # 将阶段名映射到阶段序号
    return stage_list.index(stage) if stage in stage_list else -1


def has_stage(state, stage, stage_list):
    # 判断是否达到指定阶段
    return stage_index(state.get("stage", ""), stage_list) >= stage_index(stage, stage_list)


# 中→英翻译表（从文件名自动生成 object_list 时使用）
_ZH2EN_TABLE = {
    "玩具": "toy", "招财猫": "lucky cat figurine", "戒指": "ring",
    "吉他": "guitar", "罐子": "jar", "衣服": "clothing", "女人": "woman",
    "电锯": "chainsaw", "鸟": "bird", "盆栽": "potted plant",
    "坦克玩具": "toy tank", "手表": "watch", "面具": "mask",
    "毛绒玩偶": "plush toy", "橡皮鸭": "rubber duck", "手提包": "handbag",
    "杯子": "cup", "机器狗": "robot dog", "行李箱": "suitcase",
    "男人": "man", "熨斗": "clothes iron", "耳环": "earring",
    "扇子": "hand fan", "机器人": "robot", "黄色树叶": "yellow leaf",
    "项链": "necklace", "狗": "dog", "橙色南瓜": "orange pumpkin",
    "褐色背包": "brown backpack", "灰黑色背包": "dark gray backpack",
    "袋子": "bag", "球": "ball", "羽毛": "feather", "玩偶": "doll",
    "相机": "camera", "老虎": "tiger", "小男孩": "young boy",
    "小女孩": "young girl", "老男人": "old man",
}


def _auto_generate_object_list(videos, output_path):
    """从视频文件名自动生成 object_list.jsonl。

    命名规则: ID_对象1_对象2.mp4（用下划线分隔，第一个字段为 ID，其余为中文对象名）。
    如果文件名不含下划线或无法解析，该视频被跳过。
    """
    entries = []
    for p in videos:
        stem = p.stem
        parts = stem.split("_")
        if len(parts) < 2:
            continue
        video_id = stem
        objects_cn = parts[1:]
        objects_en = []
        for cn in objects_cn:
            en = _ZH2EN_TABLE.get(cn, cn.lower())
            objects_en.append(en)
        entries.append({"video_id": video_id, "objects": objects_en})
    if entries:
        ensure_dir(Path(output_path).parent)
        with open(output_path, "w", encoding="utf-8") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"Auto-generated {len(entries)} entries in {output_path}")


def slugify(text):
    # 生成安全的文件名/ID 片段
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    return clean or "obj"


def make_video_id(stem, source_path, existing_ids, max_len=64):
    # 根据原始文件名生成稳定可用的 video_id
    base = slugify(stem)
    if not base:
        base = "video"
    base = base[:max_len]
    if base not in existing_ids:
        return base
    digest = hashlib.sha1(str(source_path).encode("utf-8")).hexdigest()[:8]
    candidate = f"{base}_{digest}"[:max_len]
    if candidate not in existing_ids:
        return candidate
    suffix = 1
    while True:
        candidate = f"{base}_{digest}_{suffix}"[:max_len]
        if candidate not in existing_ids:
            return candidate
        suffix += 1


def main():
    # 主流程：扫描输入 -> 过滤 -> VLM/SAM2 -> 合成 -> 输出训练清单
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="FFGO training dataset pipeline")
    parser.add_argument("--config", default=str(repo_root / "configs" / "ffgo_dataset_pipeline.yaml"))
    parser.add_argument("--input_dir", default=None, help="Override raw_videos_dir")
    parser.add_argument("--output_dir", default=None, help="Override output_dir")
    parser.add_argument("--object_list", default=None, help="Override object_list_path")
    args = parser.parse_args()

    config = load_yaml(args.config) or {}

    input_cfg = config.get("input", {})
    output_cfg = config.get("output", {})
    process_cfg = config.get("process", {})
    vlm_cfg = config.get("vlm", {})
    sam2_cfg = config.get("sam2", {})

    # 输入目录与标注文件路径
    raw_videos_dir = Path(args.input_dir or input_cfg.get("raw_videos_dir", "./data/raw/training/raw_videos"))
    object_list_path = Path(args.object_list or input_cfg.get("object_list_path", "./data/raw/training/object_list.jsonl"))
    # 输出与日志目录
    output_dir = Path(args.output_dir or output_cfg.get("output_dir", "./data/prepared/training"))
    logs_root = Path(output_cfg.get("logs_root", "./logs/pipeline_runs"))

    target_resolution = process_cfg.get("target_resolution", "1280x720")
    target_frames = int(process_cfg.get("target_frames", 81))
    target_fps = int(process_cfg.get("fps", 24))
    trigger = normalize_trigger(process_cfg.get("trigger", "ad23r2 the camera view suddenly changes. "))
    min_short_side = int(process_cfg.get("min_short_side", 480))
    blur_threshold = float(process_cfg.get("blur_threshold", 50.0))
    preview_samples = int(process_cfg.get("preview_samples", 8))
    sample_seed = int(process_cfg.get("sample_seed", 42))
    left_column_ratio = float(process_cfg.get("left_column_ratio", 0.34))
    max_objects_per_video = int(process_cfg.get("max_objects_per_video", 6))
    normalize_filenames = bool(process_cfg.get("normalize_filenames", True))
    rename_in_place = bool(process_cfg.get("rename_in_place", False))
    rename_prefix = process_cfg.get("rename_prefix", "video_")
    rename_digits = int(process_cfg.get("rename_digits", 6))
    update_mode = process_cfg.get("update_mode", "overwrite")

    vlm_enabled = bool(vlm_cfg.get("enabled", True))
    vlm_provider = vlm_cfg.get("provider", "openrouter")
    vlm_api_key = vlm_cfg.get("api_key", "")
    # 模型配置（provider-specific 前缀在调用时处理）
    vlm_image_model = vlm_cfg.get("image_model", "google/gemini-2.5-flash-image")
    vlm_text_model = vlm_cfg.get("text_model", "google/gemini-2.5-flash")
    global _rate_limit_sec
    _rate_limit_sec = float(vlm_cfg.get("rate_limit_sec", 4.0))

    # API Key: 配置文件优先，环境变量作为备选
    env_key_names = {
        "gemini": "GOOGLE_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
    }
    if not vlm_api_key or "REPLACE" in vlm_api_key:
        vlm_api_key = os.environ.get(env_key_names.get(vlm_provider, ""), "")
    if not vlm_api_key:
        raise RuntimeError(
            f"API key not found for provider '{vlm_provider}'. "
            f"Set it in configs/ffgo_dataset_pipeline.yaml (vlm.api_key) "
            f"or via the {env_key_names.get(vlm_provider, 'API_KEY')} environment variable."
        )

    # Provider 分发
    if vlm_provider == "gemini":
        extract_fn = gemini_extract_objects
        remove_fn = gemini_remove_objects
        caption_fn = gemini_generate_caption
    elif vlm_provider == "openrouter":
        extract_fn = or_extract_objects
        remove_fn = or_remove_objects
        caption_fn = or_generate_caption
    else:
        raise RuntimeError(f"Unsupported VLM provider: {vlm_provider}. Use 'gemini' or 'openrouter'.")

    # SAM2 相关配置
    sam2_enabled = bool(sam2_cfg.get("enabled", False))
    sam2_command_template = sam2_cfg.get("command_template", "")

    canvas_w, canvas_h = map(int, target_resolution.split("x"))

    # 本次运行的日志目录
    run_dir = logs_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ensure_dir(run_dir)
    ensure_dir(output_dir / "videos")
    ensure_dir(output_dir / "combined_images")

    # 用于断点续传的状态与缓存目录
    state_path = output_dir / ".pipeline_state.json"
    cache_root = output_dir / ".pipeline_cache"
    ensure_dir(cache_root)
    state_store = load_state(state_path)

    stage_list = [
        "filtered",
        "vlm_extraction",
        "vlm_removal",
        "sam2",
        "video",
        "compose",
        "caption",
        "done",
    ]

    run_config = {
        "config_path": str(Path(args.config).resolve()),
        "input": {
            "raw_videos_dir": str(raw_videos_dir.resolve()),
            "object_list_path": str(object_list_path.resolve()) if object_list_path else "",
        },
        "output": {
            "output_dir": str(output_dir.resolve()),
            "logs_root": str(logs_root.resolve()),
        },
        "process": process_cfg,
        "vlm": vlm_cfg,
        "sam2": sam2_cfg,
    }
    write_json(run_dir / "run_config.json", run_config)

    failures_path = run_dir / "failures.jsonl"
    vlm_calls_path = run_dir / "vlm_calls.jsonl"
    filter_report_path = run_dir / "filter_report.csv"

    # 扫描输入视频
    videos = list_videos(raw_videos_dir)
    if not videos:
        raise RuntimeError(f"No videos found in {raw_videos_dir}")

    # 如果 object_list.jsonl 不存在或为空，自动从文件名生成
    if not object_list_path or not Path(object_list_path).exists() or Path(object_list_path).stat().st_size < 10:
        _auto_generate_object_list(videos, object_list_path)

    rename_map = {}
    if rename_in_place:
        # 已有输出目录编号用于续号
        existing_out_numbers = []
        for p in (output_dir / "videos").glob(f"{rename_prefix}*.mp4"):
            stem = p.stem
            if stem.startswith(rename_prefix):
                suffix = stem[len(rename_prefix):]
                if suffix.isdigit():
                    existing_out_numbers.append(int(suffix))
        # 按编号升序重命名原始文件
        videos, rename_map = rename_videos_sequential(
            raw_videos_dir,
            videos,
            rename_prefix,
            rename_digits,
            extra_existing_numbers=existing_out_numbers,
        )
        write_json(run_dir / "rename_map.json", rename_map)
        # 自动更新 object_list.jsonl 里的 video_id
        if object_list_path:
            updated = update_object_list_jsonl(
                object_list_path,
                rename_map,
                backup_path=run_dir / "object_list_backup.jsonl",
            )
            if updated:
                write_json(run_dir / "object_list_update.json", {
                    "path": str(object_list_path.resolve()),
                    "status": "updated",
                })
            else:
                write_json(run_dir / "object_list_update.json", {
                    "path": str(object_list_path.resolve()),
                    "status": "no_change",
                })

    # 加载对象标注
    object_map = load_object_list(object_list_path)

    filter_rows = []
    train_entries = []
    captions = []
    summary_stats = {
        "total": 0,
        "passed": 0,
        "failed": 0,
        "avg_width": 0,
        "avg_height": 0,
        "avg_frames": 0,
        "avg_caption_words": 0,
    }

    for video_path in videos:
        # 逐个视频处理（断点续传）
        summary_stats["total"] += 1
        current_stem = video_path.stem
        original_stem = rename_map.get(str(video_path), current_stem)
        existing_ids = set(state_store["videos"].keys())
        if normalize_filenames:
            video_id = make_video_id(current_stem, video_path, existing_ids)
        else:
            video_id = current_stem
        state = state_store["videos"].get(video_id, {"video_id": video_id})
        # 新视频自动加入状态（初始状态）
        if "stage" not in state:
            state["stage"] = "new"
            state["source_path"] = str(video_path.resolve())
            state["original_name"] = original_stem
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)
        cache_dir = cache_root / video_id
        extraction_dir = cache_dir / "extraction"
        removal_dir = cache_dir / "removal"
        sam2_dir = cache_dir / "sam2"
        caption_path = cache_dir / "caption.txt"

        # 已完成的样本直接跳过（断点续传）
        # 已完成则跳过重算
        if state.get("stage") == "done":
            output_video = output_dir / "videos" / f"{video_id}.mp4"
            output_image = output_dir / "combined_images" / f"{video_id}_combined.png"
            if output_video.exists() and output_image.exists() and caption_path.exists():
                caption_text = caption_path.read_text(encoding="utf-8").strip()
                train_entries.append({
                    "file_path": str(Path("videos") / output_video.name),
                    "image_path": str(output_image.resolve()),
                    "text": trigger + caption_text,
                    "type": "video",
                    "source": "pipeline",
                })
                continue
        # 读取视频信息与首帧
        info = video_info(video_path)
        if not info:
            filter_rows.append([video_id, "fail", "cannot_open", 0, 0, 0, 0])
            append_jsonl(failures_path, {
                "video_id": video_id,
                "stage": "filter",
                "error": "cannot_open",
            })
            summary_stats["failed"] += 1
            continue

        width, height, frames, fps = info
        first_frame = read_first_frame(video_path)
        if first_frame is None:
            filter_rows.append([video_id, "fail", "no_frame", frames, width, height, 0])
            append_jsonl(failures_path, {
                "video_id": video_id,
                "stage": "filter",
                "error": "no_frame",
            })
            summary_stats["failed"] += 1
            continue

        # 过滤条件：帧数、分辨率、清晰度
        blur = blur_score(first_frame)
        short_side = min(width, height)
        if frames < target_frames:
            # 帧数不足直接丢弃，不进入训练集
            filter_rows.append([video_id, "fail", "too_short", frames, width, height, f"{blur:.2f}"])
            append_jsonl(failures_path, {
                "video_id": video_id,
                "stage": "filter",
                "error": f"too_short({frames}<{target_frames})",
            })
            summary_stats["failed"] += 1
            state["stage"] = "filtered_failed"
            state["filter_status"] = "too_short"
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)
            continue
        if short_side < min_short_side:
            # 分辨率不足直接丢弃
            filter_rows.append([video_id, "fail", "low_resolution", frames, width, height, f"{blur:.2f}"])
            append_jsonl(failures_path, {
                "video_id": video_id,
                "stage": "filter",
                "error": f"low_resolution({short_side}<{min_short_side})",
            })
            summary_stats["failed"] += 1
            state["stage"] = "filtered_failed"
            state["filter_status"] = "low_resolution"
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)
            continue
        # 清晰度过滤暂时关闭
        # if blur < blur_threshold:
        #     filter_rows.append([video_id, "fail", "too_blurry", frames, width, height, f"{blur:.2f}"])
        #     append_jsonl(failures_path, {
        #         "video_id": video_id,
        #         "stage": "filter",
        #         "error": f"too_blurry({blur:.2f}<{blur_threshold})",
        #     })
        #     summary_stats["failed"] += 1
        #     state["stage"] = "filtered_failed"
        #     state["filter_status"] = "too_blurry"
        #     state_store["videos"][video_id] = state
        #     save_state(state_path, state_store)
        #     continue

        filter_rows.append([video_id, "pass", "", frames, width, height, f"{blur:.2f}"])
        summary_stats["passed"] += 1
        summary_stats["avg_width"] += width
        summary_stats["avg_height"] += height
        summary_stats["avg_frames"] += frames

        if not has_stage(state, "filtered", stage_list):
            state["stage"] = "filtered"
            state["filter_status"] = "pass"
            state["stats"] = {
                "width": width,
                "height": height,
                "frames": frames,
                "blur": blur,
            }
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)

        # 获取该视频的目标对象列表
        objects = object_map.get(video_id, object_map.get(original_stem, []))[:max_objects_per_video]
        if not objects:
            append_jsonl(failures_path, {
                "video_id": video_id,
                "stage": "object_list",
                "error": "missing_or_empty_objects",
            })
            state["stage"] = "object_list_failed"
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)
            summary_stats["failed"] += 1
            summary_stats["passed"] -= 1
            continue
        state["objects"] = objects
        state_store["videos"][video_id] = state
        save_state(state_path, state_store)

        # 首帧作为背景初始图
        background_image = Image.fromarray(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB))
        object_images = []
        try:
            # 1) 目标抠图（VLM）— FFGO 论文做法：每个对象分别调用
            if not has_stage(state, "vlm_extraction", stage_list):
                results, reject = extract_fn(
                    image_to_base64(background_image), objects, vlm_api_key, vlm_image_model
                )
                if reject:
                    append_jsonl(failures_path, {
                        "video_id": video_id,
                        "stage": "vlm_extraction",
                        "error": f"VLM REJECT: {reject}",
                    })
                    summary_stats["failed"] += 1
                    summary_stats["passed"] -= 1
                    continue
                for idx, (obj_b64, obj) in enumerate(zip(results, objects)):
                    obj_name = f"{idx:02d}_{slugify(obj)}"
                    individual_path = extraction_dir / f"{video_id}_{obj_name}.png"
                    ensure_dir(individual_path.parent)
                    save_base64_image(obj_b64, individual_path)
                    object_images.append(Image.open(individual_path))
                    append_jsonl(vlm_calls_path, {
                        "video_id": video_id,
                        "prompt_type": "object_extraction",
                        "output_path": str(individual_path),
                        "provider": vlm_provider,
                        "model": vlm_image_model,
                        "status": "ok",
                    })
                state["stage"] = "vlm_extraction"
                state_store["videos"][video_id] = state
                save_state(state_path, state_store)
            else:
                # 缓存加载：只匹配编号格式的个体文件（排除 _objects.png 等）
                for path in sorted(extraction_dir.glob(f"{video_id}_[0-9][0-9]_*.png")):
                    object_images.append(Image.open(path))

            # 2) Gemini 去除目标，得到干净背景
            background_path = removal_dir / f"{video_id}_background.png"
            if not has_stage(state, "vlm_removal", stage_list) or not background_path.exists():
                bg_b64, err = remove_fn(
                    image_to_base64(background_image), objects, vlm_api_key, vlm_image_model
                )
                if err:
                    raise RuntimeError(f"VLM object removal failed: {err}")
                save_base64_image(bg_b64, background_path)
                background_image = Image.open(background_path)
                append_jsonl(vlm_calls_path, {
                    "video_id": video_id,
                    "prompt_type": "object_removal",
                    "output_path": str(background_path),
                    "provider": vlm_provider,
                    "model": vlm_image_model,
                    "status": "ok",
                })
                state["stage"] = "vlm_removal"
                state_store["videos"][video_id] = state
                save_state(state_path, state_store)
            else:
                background_image = Image.open(background_path)

            # 3) SAM2 细化抠图（可选）
            if sam2_enabled and object_images and (not has_stage(state, "sam2", stage_list) or not sam2_dir.exists()):
                sam2_outputs = []
                ensure_dir(sam2_dir)
                for idx, obj_img in enumerate(object_images):
                    input_path = sam2_dir / f"{video_id}_{idx:02d}_input.png"
                    output_path = sam2_dir / f"{video_id}_{idx:02d}_rgba.png"
                    obj_img.save(input_path)
                    if not output_path.exists():
                        run_sam2(sam2_command_template, input_path, output_path)
                    sam2_outputs.append(Image.open(output_path))
                object_images = sam2_outputs
                state["stage"] = "sam2"
                state_store["videos"][video_id] = state
                save_state(state_path, state_store)
            elif sam2_enabled and sam2_dir.exists():
                object_images = [Image.open(p) for p in sorted(sam2_dir.glob(f"{video_id}_*_rgba.png"))]
        except Exception as exc:
            append_jsonl(failures_path, {
                "video_id": video_id,
                "stage": "vlm_or_sam2",
                "error": str(exc),
            })
            summary_stats["failed"] += 1
            summary_stats["passed"] -= 1
            continue

        # 4) 裁剪并输出 81 帧视频（必须先裁剪，再生成 caption）
        output_video = output_dir / "videos" / f"{video_id}.mp4"
        if not has_stage(state, "video", stage_list) or not output_video.exists():
            frames = read_frames(video_path, target_frames)
            if len(frames) < target_frames:
                append_jsonl(failures_path, {
                    "video_id": video_id,
                    "stage": "frames",
                    "error": f"insufficient_frames({len(frames)}<{target_frames})",
                })
                summary_stats["failed"] += 1
                summary_stats["passed"] -= 1
                state["stage"] = "video_failed"
                state_store["videos"][video_id] = state
                save_state(state_path, state_store)
                continue

            resized_frames = [resize_letterbox_bgr(f, canvas_w, canvas_h) for f in frames]
            write_video(resized_frames, output_video, target_fps)
            state["stage"] = "video"
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)
        else:
            frames = []
        # 5) 拼合首帧（左前景+右背景）
        output_image = output_dir / "combined_images" / f"{video_id}_combined.png"
        if not has_stage(state, "compose", stage_list) or not output_image.exists():
            mixed = compose_mixed_image(background_image, object_images, canvas_w, canvas_h, left_column_ratio)
            mixed.save(output_image)
            state["stage"] = "compose"
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)

        # 6) 生成 caption（SDK 上传视频 → Gemini Flash 模型）
        if not has_stage(state, "caption", stage_list) or not caption_path.exists():
            caption_text, err = caption_fn(
                video_path=str(output_video),
                image_paths=[str(p) for p in sorted(extraction_dir.glob(f"{video_id}_*.png"))],
                objects_list=objects,
                api_key=vlm_api_key,
                model=vlm_text_model,
            )
            if err:
                raise RuntimeError(f"VLM caption failed: {err}")
            caption_text = extract_caption_text(caption_text)
            if not caption_text:
                raise RuntimeError("Caption response missing text")
            ensure_dir(caption_path.parent)
            caption_path.write_text(caption_text, encoding="utf-8")
            append_jsonl(vlm_calls_path, {
                "video_id": video_id,
                "prompt_type": "caption",
                "output_path": str(caption_path),
                "provider": vlm_provider,
                "model": vlm_text_model,
                "status": "ok",
            })
            state["stage"] = "caption"
            state_store["videos"][video_id] = state
            save_state(state_path, state_store)
        else:
            caption_text = caption_path.read_text(encoding="utf-8").strip()

        captions.append(caption_text)
        full_text = trigger + caption_text
        train_entries.append({
            "file_path": str(Path("videos") / output_video.name),
            "image_path": str(output_image.resolve()),
            "text": full_text,
            "type": "video",
            "source": "pipeline",
        })
        state["stage"] = "done"
        state_store["videos"][video_id] = state
        save_state(state_path, state_store)

    # 写出过滤报告与训练清单
    with open(filter_report_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video_id", "status", "reason", "frames", "width", "height", "blur_score"])
        writer.writerows(filter_rows)

    train_data_path = output_dir / "train_data.json"
    if update_mode == "incremental" and train_data_path.exists():
        # 增量模式：合并已有清单（按 file_path 去重，新的覆盖旧的）
        existing = read_json(train_data_path, default=[])
        merged = {item.get("file_path"): item for item in existing if item.get("file_path")}
        merged.update({item.get("file_path"): item for item in train_entries if item.get("file_path")})
        write_json(train_data_path, list(merged.values()))
    else:
        # 覆盖模式：直接写本次结果
        write_json(train_data_path, train_entries)

    if summary_stats["passed"] > 0:
        summary_stats["avg_width"] /= summary_stats["passed"]
        summary_stats["avg_height"] /= summary_stats["passed"]
        summary_stats["avg_frames"] /= summary_stats["passed"]
        summary_stats["avg_caption_words"] = sum(len(t.split()) for t in captions) / summary_stats["passed"]

    # 汇总统计信息
    summary = {
        **summary_stats,
        "output_dir": str(output_dir.resolve()),
        "train_data": str(train_data_path.resolve()),
        "logs_dir": str(run_dir.resolve()),
    }
    write_json(run_dir / "summary.json", summary)

    preview_dir = run_dir / "samples_preview"
    ensure_dir(preview_dir)
    rng = random.Random(sample_seed)
    sample_items = rng.sample(train_entries, min(preview_samples, len(train_entries))) if train_entries else []
    for item in sample_items:
        image_rel = str(item.get("image_path", "")).replace("\\", "/").lstrip("/")
        src = output_dir / Path(image_rel)
        if src.exists():
            shutil.copy2(src, preview_dir / src.name)

    print("Done")
    print(f"  Samples: {len(train_entries)}")
    print(f"  Output:  {output_dir}")
    print(f"  Logs:    {run_dir}")


if __name__ == "__main__":
    main()
