#!/usr/bin/env python3
"""
Canny Control Experiment — 测试两种 Canny 引入方案

Plan 2 (canny_alt): 前2帧=Canny拼贴, 后2帧=产品拼贴 (VAE混合)
Plan E (canny_overlay): Canny边缘叠加在产品RGBA上 (强对比)

用法:
  python canny_exp/infer_canny.py \
      --config_path .../wan_civitai_5b.yaml \
      --model_dir /path/to/Wan2.2-TI2V-5B \
      --lora_path .../checkpoint-650.safetensors \
      --infer_config .../batch_000.json \
      --output_dir .../canny_exp_output \
      --mode canny_alt   # 或 canny_overlay
"""
import argparse, json, logging, os, sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from omegaconf import OmegaConf
from scipy.ndimage import maximum_filter
from tqdm import tqdm

# VideoX-Fun 路径
_current = os.path.dirname(os.path.abspath(__file__))
_videox = os.path.join(_current, "..", "FFGO-Video-Customization", "VideoX-Fun")
sys.path.insert(0, _videox)

from videox_fun.models import AutoencoderKLWan3_8, WanT5EncoderModel, Wan2_2Transformer3DModel
from videox_fun.pipeline import Wan2_2TI2VPipeline
from videox_fun.utils.lora_utils_select import merge_lora
from videox_fun.utils.utils import get_image_to_video_latent, save_videos_grid
from diffusers import FlowMatchEulerDiscreteScheduler

sys.path.insert(0, os.path.join(_current, "..", "scripts"))
from infer_ti2v import build_pipeline, snap_resolution, lookup_source_resolution

logger = logging.getLogger(__name__)

# ============================================================
# Canny 边缘提取
# ============================================================

def extract_canny_edges(rgba_img, threshold=50):
    """从 RGBA 产品图提取 Canny 边缘 (Sobel + 膨胀)。白底黑线。"""
    rgb = rgba_img.convert("RGB")
    kern_h = (-1, -2, -1, 0, 0, 0, 1, 2, 1)
    kern_v = (-1, 0, 1, -2, 0, 2, -1, 0, 1)
    gh = rgb.convert("L").filter(ImageFilter.Kernel((3, 3), kern_h, scale=1, offset=0))
    gv = rgb.convert("L").filter(ImageFilter.Kernel((3, 3), kern_v, scale=1, offset=0))
    mag = np.sqrt(np.array(gh, dtype=float)**2 + np.array(gv, dtype=float)**2)
    mag = np.clip(mag, 0, 255).astype(np.uint8)
    # 白底黑线: 边缘区域→0(黑), 非边缘→255(白)
    result = np.full_like(mag, 255)
    result[mag >= threshold] = 0
    result = maximum_filter(result, size=2)
    return Image.fromarray(result).convert("L")


# ============================================================
# 拼贴构建
# ============================================================

def compose_collage(background, left_image, left_mode, canvas_w=1280, canvas_h=720, left_ratio=0.34):
    """
    构建 FFGO 风格拼贴首帧。
    left_mode: "product" 或 "canny" — 决定左侧放什么。
    """
    left_w = int(canvas_w * left_ratio)
    right_w = canvas_w - left_w
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    # 右侧背景
    bg_rgb = background.convert("RGB")
    ratio = min(right_w / bg_rgb.width, canvas_h / bg_rgb.height)
    nw = max(1, int(bg_rgb.width * ratio))
    nh = max(1, int(bg_rgb.height * ratio))
    bg_s = bg_rgb.resize((nw, nh), Image.LANCZOS)
    px = (right_w - nw) // 2
    py = (canvas_h - nh) // 2
    rp = Image.new("RGB", (right_w, canvas_h), (255, 255, 255))
    rp.paste(bg_s, (px, py))
    canvas.paste(rp, (left_w, 0))

    # 左侧
    if left_mode == "canny":
        # 纯白底 + Canny 黑线(高对比)
        slot = Image.new("RGB", (left_w, canvas_h), (255, 255, 255))
        canny = extract_canny_edges(left_image, threshold=50)
        r = min(left_w / canny.width, canvas_h / canny.height)
        nw2 = max(1, int(canny.width * r))
        nh2 = max(1, int(canny.height * r))
        canny_s = canny.resize((nw2, nh2), Image.LANCZOS).convert("RGB")
        ox = (left_w - nw2) // 2
        oy = (canvas_h - nh2) // 2
        slot.paste(canny_s, (ox, oy))
        canvas.paste(slot, (0, 0))
    else:
        # 产品 RGBA
        slot = Image.new("RGBA", (left_w, canvas_h), (255, 255, 255, 255))
        obj = left_image.convert("RGBA")
        r = min(left_w / obj.width, canvas_h / obj.height)
        nw2 = max(1, int(obj.width * r))
        nh2 = max(1, int(obj.height * r))
        obj_s = obj.resize((nw2, nh2), Image.LANCZOS)
        ox = (left_w - nw2) // 2
        oy = (canvas_h - nh2) // 2
        slot.paste(obj_s, (ox, oy), obj_s)
        canvas.paste(slot.convert("RGB"), (0, 0))

    return canvas


# ============================================================
# Plan E: Canny 叠加在产品上方
# ============================================================

def compose_collage_overlay(background, product_rgba, canvas_w=1280, canvas_h=720, left_ratio=0.34, opacity=80):
    """方案 E：白底 + 产品 RGBA + Canny 叠在最上层 (强对比)。"""
    left_w = int(canvas_w * left_ratio)
    right_w = canvas_w - left_w
    canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))

    # 右侧背景
    bg_rgb = background.convert("RGB")
    ratio = min(right_w / bg_rgb.width, canvas_h / bg_rgb.height)
    nw = max(1, int(bg_rgb.width * ratio))
    nh = max(1, int(bg_rgb.height * ratio))
    bg_s = bg_rgb.resize((nw, nh), Image.LANCZOS)
    px = (right_w - nw) // 2
    py = (canvas_h - nh) // 2
    rp = Image.new("RGB", (right_w, canvas_h), (255, 255, 255))
    rp.paste(bg_s, (px, py))
    canvas.paste(rp, (left_w, 0))

    # 左侧: 白底 + 产品 + Canny叠在上面
    slot = Image.new("RGBA", (left_w, canvas_h), (255, 255, 255, 255))
    obj = product_rgba.convert("RGBA")
    r2 = min(left_w / obj.width, canvas_h / obj.height)
    nw2 = max(1, int(obj.width * r2))
    nh2 = max(1, int(obj.height * r2))
    obj_s = obj.resize((nw2, nh2), Image.LANCZOS)
    ox = (left_w - nw2) // 2
    oy = (canvas_h - nh2) // 2
    slot.paste(obj_s, (ox, oy), obj_s)

    # Canny 叠在上面
    canny = extract_canny_edges(product_rgba, threshold=50)
    edge_rgba = Image.new("RGBA", canny.size, (0, 0, 0, 0))
    edge_rgba.paste((0, 0, 0, opacity), mask=canny)
    r3 = min(left_w / edge_rgba.width, canvas_h / edge_rgba.height)
    nw3 = max(1, int(edge_rgba.width * r3))
    nh3 = max(1, int(edge_rgba.height * r3))
    edge_s = edge_rgba.resize((nw3, nh3), Image.LANCZOS)
    ox3 = (left_w - nw3) // 2
    oy3 = (canvas_h - nh3) // 2
    slot.paste(edge_s, (ox3, oy3), edge_s)

    canvas.paste(slot.convert("RGB"), (0, 0))
    return canvas


# ============================================================
# Plan 2 自定义 input_video 构建
# ============================================================

def build_alt_input_video(canny_collage, product_collage, video_length, sample_size):
    """
    构建 Plan 2 的 input_video:
    - 前2帧 = Canny拼贴
    - 后2帧 = 产品拼贴
    - 其余帧复制产品拼贴
    Mask: 前4帧保留, 后续生成
    """
    h, w = sample_size
    def img_to_tensor(img):
        arr = np.array(img.resize((w, h), Image.LANCZOS))
        return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

    canny_t = img_to_tensor(canny_collage)
    prod_t = img_to_tensor(product_collage)

    frames = []
    for i in range(video_length):
        if i < 2:
            frames.append(canny_t)
        else:
            frames.append(prod_t)
    input_video = torch.stack(frames, dim=1).unsqueeze(0)  # [1, C, T, H, W]

    mask = torch.zeros(1, 1, video_length, h, w, dtype=torch.uint8)
    mask[:, :, 4:, :, :] = 255  # 帧4+自由生成
    return input_video, mask


# ============================================================
# 主流程
# ============================================================

@torch.no_grad()
def run_experiment(pipe, device, vae_ratio, args):
    samples = json.load(open(args.infer_config, encoding="utf-8"))
    if args.max_samples > 0:
        samples = samples[:args.max_samples]
    print(f"Mode: {args.mode}  |  Samples: {len(samples)}")

    default_h, default_w = snap_resolution(args.width, args.height, vae_ratio)
    weight_dtype = next(pipe.vae.parameters()).dtype
    os.makedirs(args.output_dir, exist_ok=True)

    negative_prompt = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
        "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指"
    )

    for i, sample in enumerate(tqdm(samples, desc=f"Inference[{args.mode}]")):
        image_path = sample.get("image_path", "")
        prompt = sample.get("text", "")
        if not os.path.exists(image_path):
            logger.warning(f"[{i}] SKIP: {image_path}")
            continue

        # 从 batch JSON 的 image_path 解析首帧文件
        # 格式: .../first_frames/{video_name}_to_{product}_first_frame.png
        stem = Path(image_path).stem
        video_name = stem.split("_to_")[0] if "_to_" in stem else ""

        # 从 easy.json 找产品图和视频信息
        easy_tasks = json.load(open(args.eval_json, encoding="utf-8")) if args.eval_json else []
        product_img_path = None
        product_dir = args.product_dir or "/home/hxiaoap/pvtt_evaluation_datasets/product_images"
        for t in easy_tasks:
            if video_name and t.get("video_name", "") == video_name:
                ti = t.get("target_product_image", "")
                if ti:
                    p = os.path.join(product_dir, os.path.basename(ti))
                    if os.path.exists(p):
                        product_img_path = p
                break

        # 加载产品图 (RGBA)
        if product_img_path:
            product_rgba = Image.open(product_img_path).convert("RGBA")
            # 背景：从首帧拼贴图提取右侧
            first_frame = Image.open(image_path).convert("RGB")
            lw = int(first_frame.width * 0.34)
            background = first_frame.crop((lw, 0, first_frame.width, first_frame.height))
        else:
            # 回退：从 eval_prepared 缓存加载
            import glob as _g
            cache_base = f"/home/hxiaoap/pvtt_eval_ffgo_prepared/backgrounds"
            bg_candidates = list(Path(cache_base).glob(f"*{video_name}*background*"))
            if bg_candidates:
                background = Image.open(bg_candidates[0]).convert("RGB")
            else:
                # 最终回退：从首帧裁剪右侧
                first_frame = Image.open(image_path).convert("RGB")
                lw = int(first_frame.width * 0.34)
                background = first_frame.crop((lw, 0, first_frame.width, first_frame.height))
            # 产品图从首帧左侧提取
            first_frame = Image.open(image_path).convert("RGB")
            lw = int(first_frame.width * 0.34)
            product_rgba = first_frame.crop((0, 0, lw, first_frame.height)).convert("RGBA")

        # 确定分辨率
        if args.resolution_mode == "match_source":
            src_res = lookup_source_resolution(image_path, args.eval_json)
            if src_res:
                cur_h, cur_w = snap_resolution(src_res[1], src_res[0], vae_ratio)
            else:
                cur_h, cur_w = default_h, default_w
        else:
            cur_h, cur_w = default_h, default_w

        video_length = args.frames

        if args.mode == "canny_alt":
            # Plan 2: 用产品拼贴走标准 pipeline, 再 patch 前2帧为 Canny 拼贴
            canny_col = compose_collage(background, product_rgba, "canny")
            prod_col = compose_collage(background, product_rgba, "product")
            canny_col.save(os.path.join(args.output_dir, f"debug_{i:02d}_canny_collage.png"))
            prod_col.save(os.path.join(args.output_dir, f"debug_{i:02d}_product_collage.png"))

            # 用产品拼贴文件路径调 pipeline（get_image_to_video_latent 需要路径或list）
            prod_path = os.path.join(args.output_dir, f"debug_{i:02d}_product_collage.png")
            input_video, input_video_mask, _ = get_image_to_video_latent(
                prod_path, None, video_length=video_length, sample_size=[cur_h, cur_w])
            # 前2帧替换为 Canny 拼贴
            canny_arr = np.array(canny_col.resize((cur_w, cur_h), Image.LANCZOS))
            canny_t = torch.from_numpy(canny_arr).permute(2, 0, 1).float() / 255.0
            input_video = input_video.clone()
            input_video[:, :, :2, :, :] = canny_t.unsqueeze(0).unsqueeze(2)

            g = torch.Generator(device=device).manual_seed(args.seed)
            with torch.autocast("cuda", dtype=weight_dtype):
                output = pipe(
                    prompt, num_frames=video_length, negative_prompt=negative_prompt,
                    height=cur_h, width=cur_w, guidance_scale=6.0, generator=g,
                    video=input_video, mask_video=input_video_mask,
                ).videos
            frames = output

        else:  # canny_overlay (Plan E)
            collage = compose_collage_overlay(background, product_rgba)
            overlay_path = os.path.join(args.output_dir, f"debug_{i:02d}_overlay_collage.png")
            collage.save(overlay_path)
            input_video, input_video_mask, _ = get_image_to_video_latent(
                overlay_path, None, video_length=video_length, sample_size=[cur_h, cur_w])

            g = torch.Generator(device=device).manual_seed(args.seed)
            with torch.autocast("cuda", dtype=weight_dtype):
                output = pipe(
                    prompt, num_frames=video_length, negative_prompt=negative_prompt,
                    height=cur_h, width=cur_w, guidance_scale=6.0, generator=g,
                    video=input_video, mask_video=input_video_mask,
                ).videos
            frames = output

        # 保存 (前4帧丢弃)
        out_path = os.path.join(args.output_dir, f"sample_{i:02d}.mp4")
        save_videos_grid(frames[:, :, 4:], out_path)
        print(f"[{i}] {out_path}")

    print(f"Done — {len(samples)} samples → {args.output_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--lora_path", required=True)
    parser.add_argument("--infer_config", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mode", required=True, choices=["canny_alt", "canny_overlay"])
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval_json", default="")
    parser.add_argument("--product_dir", default="")
    parser.add_argument("--resolution_mode", default="fixed")
    parser.add_argument("--max_samples", type=int, default=4)
    parser.add_argument("--guidance_scale", type=float, default=6.0)
    parser.add_argument("--mixed_precision", default="bf16")
    args = parser.parse_args()

    weight_dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float16
    config = OmegaConf.load(args.config_path)
    pipe, device, vae_ratio = build_pipeline(args, config, weight_dtype)
    run_experiment(pipe, device, vae_ratio, args)

if __name__ == "__main__":
    main()
