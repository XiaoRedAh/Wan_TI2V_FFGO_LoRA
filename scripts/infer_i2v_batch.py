#!/usr/bin/env python3
"""I2V-14B batch inference — reads a batch JSON, runs FFGO pipeline for each sample."""
import argparse, json, os, sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

# ---- 将 VideoX-Fun 加入 path ----
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VIDEOX_FUN = os.path.join(REPO_ROOT, "FFGO-Video-Customization", "VideoX-Fun")
sys.path.insert(0, VIDEOX_FUN)

from videox_fun.models import (AutoencoderKLWan, WanT5EncoderModel, Wan2_2Transformer3DModel)
from videox_fun.pipeline import Wan2_2I2VPipeline
from videox_fun.utils.lora_utils import merge_lora
from videox_fun.utils.utils import get_image_to_video_latent, save_videos_grid
from diffusers import FlowMatchEulerDiscreteScheduler


def snap_resolution(w, h, vae_ratio):
    """Snap to even multiples of VAE ratio (required by pipeline mask subsampling)."""
    step = vae_ratio * 2
    w = max(step, (w // step) * step)
    h = max(step, (h // step) * step)
    return h, w


def lookup_source_resolution(image_path, eval_json_path):
    """从 easy.json 中查找源视频的原始分辨率。返回 (height, width) 或 None。"""
    if not eval_json_path or not os.path.exists(eval_json_path):
        return None
    tasks = json.load(open(eval_json_path, encoding="utf-8"))
    stem = Path(image_path).stem
    video_name = stem.split("_to_")[0] if "_to_" in stem else ""
    if not video_name:
        return None
    for t in tasks:
        if t.get("video_name", "") == video_name:
            return t.get("video_height"), t.get("video_width")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", required=True)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--lora_low", required=True)
    parser.add_argument("--lora_high", required=True)
    parser.add_argument("--infer_config", required=True, help="batch JSON")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resolution", default="1280x720")
    parser.add_argument("--frames", type=int, default=81)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution_mode", default="match_source", choices=["fixed", "match_source"])
    parser.add_argument("--eval_json", default="")
    parser.add_argument("--max_samples", type=int, default=0, help="Limit samples per batch (0 = all).")
    args = parser.parse_args()

    weight_dtype = torch.bfloat16
    device = torch.device("cuda")

    model_cfg = OmegaConf.load(args.config_path)
    tcfg = OmegaConf.to_container(model_cfg["transformer_additional_kwargs"])

    # ---- 加载模型 ----
    vae = AutoencoderKLWan.from_pretrained(
        os.path.join(args.model_dir, model_cfg["vae_kwargs"]["vae_subpath"]),
        additional_kwargs=OmegaConf.to_container(model_cfg["vae_kwargs"]),
    ).to(device, dtype=weight_dtype).eval()

    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.model_dir, model_cfg["text_encoder_kwargs"]["text_encoder_subpath"]),
        additional_kwargs=OmegaConf.to_container(model_cfg["text_encoder_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=weight_dtype,
    ).eval()

    # MoE: low-noise transformer + high-noise transformer
    low_subdir = tcfg.get("transformer_low_noise_model_subpath", "./")
    high_subdir = tcfg.get("transformer_high_noise_model_subpath", None)

    trans_low = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(args.model_dir, low_subdir), transformer_additional_kwargs=tcfg,
    ).to(weight_dtype).eval()

    trans_high = None
    if high_subdir:
        trans_high = Wan2_2Transformer3DModel.from_pretrained(
            os.path.join(args.model_dir, high_subdir), transformer_additional_kwargs=tcfg,
        ).to(weight_dtype).eval()

    scheduler = FlowMatchEulerDiscreteScheduler(
        **{k: v for k, v in OmegaConf.to_container(model_cfg["scheduler_kwargs"]).items()
           if k in FlowMatchEulerDiscreteScheduler.__init__.__code__.co_varnames}
    )

    # Load tokenizer
    from transformers import AutoTokenizer
    tok_path = os.path.join(args.model_dir, model_cfg["text_encoder_kwargs"].get("tokenizer_subpath", "google/umt5-xxl"))
    tokenizer = AutoTokenizer.from_pretrained(tok_path)

    pipe = Wan2_2I2VPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, vae=vae,
        transformer=trans_low, transformer_2=trans_high, scheduler=scheduler,
    ).to(device)

    # ---- 合并 LoRA（low + high 各一个） ----
    from safetensors.torch import load_file
    lora_state = load_file(args.lora_low)
    pipe = merge_lora(pipe, args.lora_low, 1, device=device)

    if trans_high is not None and args.lora_high:
        pipe = merge_lora(pipe, args.lora_high, 1, device=device, sub_transformer_name="transformer_2")

    # ---- 分辨率设置 ----
    vae_ratio = model_cfg["vae_kwargs"].get("spatial_compression_ratio", 8)
    default_h, default_w = map(int, args.resolution.split("x"))
    if args.resolution_mode == "match_source":
        print(f"Resolution mode: match_source (snap to VAE ratio={vae_ratio})")
    else:
        print(f"Resolution: {default_h}x{default_w} (fixed)")

    # ---- 读取 batch JSON ----
    samples = json.load(open(args.infer_config))
    if args.max_samples > 0:
        samples = samples[:args.max_samples]
    print(f"Loaded {len(samples)} samples from {args.infer_config}")
    os.makedirs(args.output_dir, exist_ok=True)

    boundary = tcfg.get("boundary", 0.900)
    negative_prompt = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
                       "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指")

    for i, sample in enumerate(samples):
        image_path = sample["image_path"]
        prompt = sample["text"]
        seed = sample.get("seed_num", 1)

        if not os.path.exists(image_path):
            print(f"[{i}] SKIP — image not found: {image_path}")
            continue

        # 分辨率：snap 到偶数倍 latent 维度（避免管道内 mask[::2,::2] 错位）
        if args.resolution_mode == "match_source":
            src_res = lookup_source_resolution(image_path, args.eval_json)
            if src_res:
                cur_h, cur_w = snap_resolution(src_res[1], src_res[0], vae_ratio)
            else:
                cur_h, cur_w = snap_resolution(default_w, default_h, vae_ratio)
        else:
            cur_h, cur_w = snap_resolution(default_w, default_h, vae_ratio)

        generator = torch.Generator(device=device).manual_seed(args.seed)
        video_length = args.frames

        input_video, input_video_mask, _ = get_image_to_video_latent(
            image_path, None, video_length=video_length, sample_size=[cur_h, cur_w]
        )

        with torch.no_grad(), torch.autocast("cuda", dtype=weight_dtype):
            sample_out = pipe(
                prompt, num_frames=video_length, negative_prompt=negative_prompt,
                height=cur_h, width=cur_w, guidance_scale=6.0, generator=generator,
                video=input_video, mask_video=input_video_mask,
            ).videos

        out_path = os.path.join(args.output_dir, f"sample_{i:03d}.mp4")
        save_videos_grid(sample_out, out_path)
        print(f"[{i}] {out_path}")

    print(f"Done — {len(samples)} samples → {args.output_dir}")


if __name__ == "__main__":
    main()
