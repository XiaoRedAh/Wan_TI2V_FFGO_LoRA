#!/usr/bin/env python3
"""
TI2V-5B LoRA 推理脚本（精简版，不依赖训练代码）

从 infer_lora_transition.py 提取核心推理逻辑，移除了训练残留代码（optimizer/dataset/lr_scheduler）。
所有参数均可通过 CLI 或 YAML 配置文件传入，不再有硬编码值。

用法:
  python scripts/infer_ti2v.py \
      --config_path config/wan2.2/wan_civitai_5b.yaml \
      --model_dir /path/to/Wan2.2-TI2V-5B \
      --lora_path /path/to/checkpoint-650.safetensors \
      --infer_config /path/to/batch_000.json \
      --output_dir /path/to/output \
      --height 720 --width 1280 \
      --frames 81 --seed 42
"""
import argparse, json, logging, os, sys
from pathlib import Path

import numpy as np
import torch
from diffusers import FlowMatchEulerDiscreteScheduler
from omegaconf import OmegaConf
from PIL import Image
from tqdm import tqdm

# VideoX-Fun 路径
_current = os.path.dirname(os.path.abspath(__file__))
_videox = os.path.join(_current, "..", "FFGO-Video-Customization", "VideoX-Fun")
sys.path.insert(0, _videox)

from videox_fun.models import (
    AutoencoderKLWan, AutoencoderKLWan3_8,
    WanT5EncoderModel, Wan2_2Transformer3DModel,
)
from videox_fun.pipeline import Wan2_2TI2VPipeline
from videox_fun.utils.lora_utils_select import merge_lora
from videox_fun.utils.utils import get_image_to_video_latent, save_videos_grid

logger = logging.getLogger(__name__)


def snap_resolution(w, h, vae_ratio):
    """Snap to even multiples of VAE ratio (required by pipeline mask subsampling)."""
    step = vae_ratio * 2  # mask[::2,::2] subsampling requires even latent dims
    w = max(step, (w // step) * step)
    h = max(step, (h // step) * step)
    return h, w


def lookup_source_resolution(image_path, eval_json_path):
    """从 easy.json 中查找源视频的原始分辨率。返回 (height, width) 或 None。"""
    if not eval_json_path or not os.path.exists(eval_json_path):
        return None
    tasks = json.load(open(eval_json_path, encoding="utf-8"))
    # 从 image_path 提取 video_name（首帧文件名格式: {video_name}_to_{product}_first_frame.png）
    stem = Path(image_path).stem
    video_name = stem.split("_to_")[0] if "_to_" in stem else ""
    if not video_name:
        return None
    # 在 easy.json 中按 video_name 查找
    for t in tasks:
        if t.get("video_name", "") == video_name:
            return t.get("video_height"), t.get("video_width")
    return None


def build_pipeline(args, config, weight_dtype):
    """加载模型 + LoRA，返回 pipeline。"""
    device = torch.device("cuda")

    # Tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        os.path.join(args.model_dir, config["text_encoder_kwargs"].get("tokenizer_subpath", "tokenizer")),
    )

    # Text encoder
    text_encoder = WanT5EncoderModel.from_pretrained(
        os.path.join(args.model_dir, config["text_encoder_kwargs"].get("text_encoder_subpath", "text_encoder")),
        additional_kwargs=OmegaConf.to_container(config["text_encoder_kwargs"]),
        low_cpu_mem_usage=True, torch_dtype=weight_dtype,
    ).eval()

    # VAE
    vae_cls = {"AutoencoderKLWan": AutoencoderKLWan, "AutoencoderKLWan3_8": AutoencoderKLWan3_8}[
        config["vae_kwargs"].get("vae_type", "AutoencoderKLWan3_8")
    ]
    vae = vae_cls.from_pretrained(
        os.path.join(args.model_dir, config["vae_kwargs"].get("vae_subpath", "vae")),
        additional_kwargs=OmegaConf.to_container(config["vae_kwargs"]),
    ).to(device, dtype=weight_dtype).eval()

    # Transformer
    tcfg = OmegaConf.to_container(config["transformer_additional_kwargs"])
    transformer = Wan2_2Transformer3DModel.from_pretrained(
        os.path.join(args.model_dir, tcfg.get("transformer_low_noise_model_subpath", "./")),
        transformer_additional_kwargs=tcfg,
    ).to(weight_dtype).eval()

    scheduler = FlowMatchEulerDiscreteScheduler(
        **{k: v for k, v in OmegaConf.to_container(config["scheduler_kwargs"]).items()
           if k in FlowMatchEulerDiscreteScheduler.__init__.__code__.co_varnames}
    )

    pipe = Wan2_2TI2VPipeline(
        tokenizer=tokenizer, text_encoder=text_encoder, vae=vae,
        transformer=transformer, scheduler=scheduler,
    ).to(device)

    print(f"Loading LoRA: {args.lora_path}")
    pipe = merge_lora(pipe, args.lora_path, 1, device=device)
    vae_ratio = config["vae_kwargs"].get("spatial_compression_ratio", 16)
    return pipe, device, vae_ratio


@torch.no_grad()
def run_inference(pipe, device, vae_ratio, args):
    """读取 infer_config JSON，逐样本推理。"""
    samples = json.load(open(args.infer_config, encoding="utf-8"))
    print(f"Loaded {len(samples)} samples from {args.infer_config}")

    if args.max_samples > 0:
        samples = samples[:args.max_samples]
        print(f"Limited to {len(samples)} samples (--max_samples={args.max_samples})")

    # 确定 per-sample 分辨率
    if args.resolution_mode == "match_source":
        print(f"Resolution mode: match_source (VAE ratio={vae_ratio})")
        if args.eval_json and os.path.exists(args.eval_json):
            print(f"  easy.json: {args.eval_json} ({len(json.load(open(args.eval_json, encoding='utf-8')))} tasks)")
        else:
            print(f"  WARNING: easy.json not found or not set (eval_json='{args.eval_json}'), will use fallback {args.height}x{args.width}")
    else:
        print(f"Resolution: {args.height}x{args.width} (fixed)")

    weight_dtype = next(pipe.vae.parameters()).dtype
    os.makedirs(args.output_dir, exist_ok=True)

    negative_prompt = (
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
        "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
        "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
        "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
    )

    for i, sample in enumerate(tqdm(samples, desc="Inference")):
        image_path = sample.get("image_path", "")
        prompt = sample.get("text", "")
        seed_num = sample.get("seed_num", 1)

        if not os.path.exists(image_path):
            logger.warning(f"[{i}] SKIP — image not found: {image_path}")
            continue

        # 分辨率：match_source 从 easy.json 查原始视频分辨率，回退时也 snap
        if args.resolution_mode == "match_source":
            src_res = lookup_source_resolution(image_path, args.eval_json)
            if src_res:
                h_src, w_src = src_res
                cur_h, cur_w = snap_resolution(w_src, h_src, vae_ratio)
                if i == 0:
                    print(f"  [sample 0] source={w_src}x{h_src} → snapped={cur_w}x{cur_h}")
            else:
                cur_h, cur_w = snap_resolution(args.width, args.height, vae_ratio)
                if i == 0:
                    print(f"  [sample 0] lookup failed, using default snapped={cur_w}x{cur_h}")
        else:
            cur_h, cur_w = snap_resolution(args.width, args.height, vae_ratio)

        for s in range(seed_num):
            if seed_num == 1:
                g = torch.Generator(device=device).manual_seed(args.seed)
                rand_seed = args.seed
            else:
                g = torch.Generator(device=device).manual_seed(
                    args.seed if s == 0 else np.random.randint(0, 10000)
                )
                rand_seed = args.seed if s == 0 else np.random.randint(0, 10000)

            video_length = args.frames
            input_video, input_video_mask, _ = get_image_to_video_latent(
                image_path, None, video_length=video_length, sample_size=[cur_h, cur_w],
            )

            with torch.autocast("cuda", dtype=weight_dtype):
                output = pipe(
                    prompt,
                    num_frames=video_length,
                    negative_prompt=negative_prompt,
                    height=cur_h,
                    width=cur_w,
                    guidance_scale=args.guidance_scale,
                    generator=g,
                    video=input_video,
                    mask_video=input_video_mask,
                ).videos

            sample_dir = os.path.join(args.output_dir, "sample")
            os.makedirs(sample_dir, exist_ok=True)
            out_name = f"sample-{i}-{rand_seed}-g{args.guidance_scale}.mp4"
            save_videos_grid(output, os.path.join(sample_dir, out_name))

    print(f"Done — {len(samples)} samples → {args.output_dir}/sample/")


def main():
    parser = argparse.ArgumentParser(description="TI2V-5B LoRA Inference (standalone)")
    parser.add_argument("--config", default=None, help="YAML config file (reads defaults)")
    parser.add_argument("--config_path", default=None)
    parser.add_argument("--model_dir", default=None)
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--infer_config", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--max_samples", type=int, default=0, help="0=all, N=first N samples")
    parser.add_argument("--resolution_mode", default=None, choices=["fixed", "match_source"],
                        help="fixed=use --height/--width; match_source=snap to source video resolution")
    parser.add_argument("--eval_json", default=None, help="easy.json path (for match_source)")
    parser.add_argument("--mixed_precision", default="bf16")
    args = parser.parse_args()

    # ---- YAML 配置读取 ----
    if args.config:
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}
        model_cfg_path = cfg.get("config_path") if args.config_path is None else args.config_path
    else:
        cfg = {}
        model_cfg_path = args.config_path

    def _get(key, default=None):
        """优先 CLI 参数 → 环境变量 → YAML 配置 → 默认值。"""
        env_key = key.upper()
        return (getattr(args, key, None) or
                os.environ.get(env_key) or
                cfg.get(key) or default)

    args.config_path = model_cfg_path
    args.model_dir = _get("model_dir")
    args.lora_path = _get("lora_path")
    args.infer_config = _get("infer_config")
    args.output_dir = _get("output_dir")
    args.height = int(_get("height", 720))
    args.width = int(_get("width", 1280))
    args.frames = int(_get("frames", 81))
    args.seed = int(_get("seed", 42))
    args.guidance_scale = float(_get("guidance_scale", 6.0))
    args.resolution_mode = _get("resolution_mode", "match_source")
    args.eval_json = _get("eval_json", "")

    # 必填校验
    for field in ["config_path", "model_dir", "lora_path", "infer_config", "output_dir"]:
        if not getattr(args, field):
            parser.error(f"--{field} is required (set via CLI, env var, or YAML config)")

    print(f"Resolution: {args.height}x{args.width}  |  frames: {args.frames}")
    print(f"LoRA: {args.lora_path}")

    weight_dtype = torch.bfloat16 if args.mixed_precision == "bf16" else torch.float16
    config = OmegaConf.load(args.config_path)
    pipe, device, vae_ratio = build_pipeline(args, config, weight_dtype)
    run_inference(pipe, device, vae_ratio, args)


if __name__ == "__main__":
    main()
