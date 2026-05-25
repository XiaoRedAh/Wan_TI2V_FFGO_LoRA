#!/usr/bin/env python3
"""
PVTT 量化评估脚本：CLIP-I + DINO-I + VBench (6 维度)

用法:
  python scripts/eval_metrics.py \
      --eval_json /path/to/easy.json \
      --videos_dir /path/to/generated_videos \
      --product_dir /path/to/product_images \
      --output_dir /path/to/reports \
      --skip_frames 4

输出:
  reports/clip_i_scores.json    — 逐样本 CLIP-I 分数
  reports/dino_i_scores.json    — 逐样本 DINO-I 分数
  reports/vbench_scores.json    — 逐样本 VBench 各维度分数
  reports/summary.json          — 汇总报告
"""
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

# ============================================================
# 辅助函数
# ============================================================

def read_video_frames(video_path, skip_first=4):
    """读取视频所有帧，跳过前 skip_first 帧。返回 PIL.Image 列表。"""
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx >= skip_first:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
        idx += 1
    cap.release()
    return frames


def find_video_for_task(videos_dir, index, model_type):
    """给定视频目录和任务索引，找到对应的生成视频文件。"""
    vdir = Path(videos_dir)
    if model_type == "i2v_14b":
        # I2V-14B: sample_000.mp4, sample_001.mp4, ...
        p = vdir / f"sample_{index:03d}.mp4"
        if p.exists():
            return str(p)
    else:
        # TI2V-5B: sample-{i}-{seed}-g{guidance}.mp4, e.g. sample-0-42-g6.0.mp4
        for f in sorted(vdir.glob(f"sample-{index}-*.mp4")):
            return str(f)
    return None


def match_batch_tasks(videos_dir, batch_json_path, easy_json_path, product_dir, model_type):
    """
    将 batch JSON 中的任务与 easy.json 中的产品信息匹配，返回 (product_img, video_path) 列表。
    """
    batch_tasks = json.load(open(batch_json_path, encoding="utf-8"))
    easy_tasks = json.load(open(easy_json_path, encoding="utf-8"))

    # 构建 easy.json 查找索引：按 source_video + target_product 匹配
    easy_index = {}
    for t in easy_tasks:
        src = Path(t.get("source_video", "")).stem
        tgt = Path(t.get("target_product_image", "")).stem
        easy_index[(src, tgt)] = t

    pairs = []
    for i, bt in enumerate(batch_tasks):
        video_path = find_video_for_task(videos_dir, i, model_type)
        if video_path is None:
            continue
        # batch JSON 的 image_path 通常包含 source 信息（如 sample_000/combined.png）
        # 尝试从路径中提取 source 标识
        img_path = bt.get("image_path", "")
        # 在 easy.json 中找到最匹配的任务
        best_task = None
        for (src, tgt), t in easy_index.items():
            if src in img_path or tgt in img_path:
                best_task = t
                break
        if best_task is None and i < len(easy_tasks):
            best_task = easy_tasks[i]  # 回退：按索引匹配
        if best_task is None:
            continue
        product_img = best_task.get("target_product_image", "")
        if product_img and not os.path.isabs(product_img):
            product_img = os.path.join(product_dir, os.path.basename(product_img))
        if not product_img or not os.path.exists(product_img):
            continue
        pairs.append({
            "task_id": best_task.get("task_id", f"batch_{i}"),
            "product_img": product_img,
            "video_path": video_path,
        })
    return pairs


# ============================================================
# CLIP-I
# ============================================================

def load_clip_model(device="cuda"):
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-H-14", pretrained="laion2b_s32b_b79k")
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-H-14")
    return model, preprocess, tokenizer


@torch.no_grad()
def compute_clip_i(product_img, video_frames, model, preprocess, device="cuda"):
    """计算产品图与视频每帧的 CLIP 余弦相似度，返回 mean/max/std。"""
    prod_input = preprocess(product_img).unsqueeze(0).to(device)
    prod_feat = model.encode_image(prod_input)
    prod_feat = prod_feat / prod_feat.norm(dim=-1, keepdim=True)

    sims = []
    for frame in video_frames:
        frame_input = preprocess(frame).unsqueeze(0).to(device)
        frame_feat = model.encode_image(frame_input)
        frame_feat = frame_feat / frame_feat.norm(dim=-1, keepdim=True)
        sim = (prod_feat @ frame_feat.T).item()
        sims.append(sim)

    sims = np.array(sims)
    return float(sims.mean()), float(sims.max()), float(sims.std())


# ============================================================
# DINO-I
# ============================================================

def load_dino_model(device="cuda"):
    dinov2 = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")
    dinov2 = dinov2.to(device).eval()
    # DINOv2 图像预处理
    import torchvision.transforms as T
    preprocess = T.Compose([
        T.Resize(224),
        T.CenterCrop(224),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return dinov2, preprocess


@torch.no_grad()
def compute_dino_i(product_img, video_frames, model, preprocess, device="cuda"):
    """计算产品图与视频每帧的 DINOv2 余弦相似度，返回 mean/max/std。"""
    prod_input = preprocess(product_img).unsqueeze(0).to(device)
    prod_feat = model(prod_input)
    prod_feat = prod_feat / prod_feat.norm(dim=-1, keepdim=True)

    sims = []
    for frame in video_frames:
        frame_input = preprocess(frame).unsqueeze(0).to(device)
        frame_feat = model(frame_input)
        frame_feat = frame_feat / frame_feat.norm(dim=-1, keepdim=True)
        sim = (prod_feat @ frame_feat.T).item()
        sims.append(sim)

    sims = np.array(sims)
    return float(sims.mean()), float(sims.max()), float(sims.std())


# ============================================================
# VBench
# ============================================================

def run_vbench_metrics(video_paths, output_dir, device="cuda"):
    """在给定的视频列表上运行 VBench 6 个维度，返回逐视频分数。"""
    # 将视频放入一个临时目录结构（VBench 需要按目录组织）
    tmp_dir = Path(output_dir) / ".vbench_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    video_dir = tmp_dir / "videos"
    video_dir.mkdir(exist_ok=True)

    # 软链接/复制视频
    mapping = {}
    for i, vp in enumerate(video_paths):
        dst = video_dir / f"video_{i:05d}.mp4"
        if not dst.exists():
            import shutil
            shutil.copy2(vp, dst)
        mapping[f"video_{i:05d}"] = str(vp)

    # 调用 VBench 评估
    from vbench2_beta_i2v import I2VEvaluator

    evaluator = I2VEvaluator(device=device)
    dims = [
        "subject_consistency",
        "background_consistency",
        "motion_smoothness",
        "temporal_flickering",
        "aesthetic_quality",
        "imaging_quality",
    ]
    results = evaluator.evaluate(
        video_dir=str(video_dir),
        dimensions=dims,
    )

    # 将结果映射回原始视频路径
    per_video = defaultdict(dict)
    for dim in dims:
        dim_results = results.get(dim, {})
        if isinstance(dim_results, dict):
            for vid_name, score in dim_results.items():
                orig = mapping.get(vid_name, vid_name)
                per_video[orig][dim] = score
        else:
            # 维度只有一个总体分数
            for orig in mapping.values():
                per_video[orig][dim] = float(dim_results)

    # 清理
    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return dict(per_video)


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="PVTT Evaluation Metrics")
    parser.add_argument("--config", default=None, help="YAML config file")
    parser.add_argument("--eval_json", default=None)
    parser.add_argument("--videos_dir", default=None, help="直接指定视频目录（覆盖配置）")
    parser.add_argument("--product_dir", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--skip_frames", type=int, default=4)
    parser.add_argument("--metrics", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    # ---- 从 YAML 配置读取 ----
    if args.config:
        import yaml
        with open(args.config) as f:
            cfg = yaml.safe_load(f) or {}
    else:
        cfg = {}

    eval_run = cfg.get("eval_run", {})
    # 环境变量覆盖（方便 sbatch 快速切换）
    model = os.environ.get("EVAL_MODEL") or eval_run.get("model", "ti2v_5b")
    checkpoint = int(os.environ.get("EVAL_CKPT") or eval_run.get("checkpoint", 650))
    batch_id = int(os.environ.get("EVAL_BATCH") or eval_run.get("batch_id", 0))

    eval_json = args.eval_json or cfg.get("eval_json", "")
    product_dir = args.product_dir or cfg.get("product_dir", "")
    output_dir = args.output_dir or cfg.get("reports_dir", "./metric_reports")

    # ---- 自动解析视频目录 ----
    if args.videos_dir:
        videos_dir = args.videos_dir
    elif model == "i2v_14b":
        base = cfg.get("output_base_i2v", "")
        videos_dir = os.path.join(base, f"batch_{batch_id:03d}")
    else:  # ti2v_5b
        base = cfg.get("output_base_ti2v", "")
        videos_dir = os.path.join(base, f"ckpt_{checkpoint}_batch_{batch_id:03d}", "sample")

    # 报告子目录：加上模型+权重+批次标签
    tag = f"{model}_ckpt{checkpoint}_batch{batch_id:03d}" if model == "ti2v_5b" else f"i2v14b_batch{batch_id:03d}"
    output_dir = os.path.join(output_dir, tag)

    skip_frames = args.skip_frames or cfg.get("skip_frames", 4)
    metrics_str = args.metrics or cfg.get("metrics", "clip_i,dino_i")
    device = args.device or cfg.get("device", "cuda")

    print(f"Model: {model}  |  Checkpoint: {checkpoint}  |  Batch: {batch_id}")
    print(f"Videos dir: {videos_dir}")
    print(f"Reports dir: {output_dir}")

    os.makedirs(args.output_dir, exist_ok=True)
    metrics_list = [m.strip() for m in args.metrics.split(",")]

    # ---- 确定 batch JSON 路径 ----
    batch_json_path = os.path.join(
        "/home/hxiaoap/pvtt_eval_ffgo_prepared/infer_configs",
        f"batch_{batch_id:03d}.json"
    )

    # ---- 匹配 (产品图, 视频) 配对 ----
    pairs = match_batch_tasks(videos_dir, batch_json_path, eval_json, product_dir, model)
    print(f"Matched {len(pairs)} (product, video) pairs")

    device = args.device
    all_results = {}

    # ---- CLIP-I ----
    if "clip_i" in metrics_list:
        print("\n=== Computing CLIP-I ===")
        model, preprocess, _ = load_clip_model(device)
        clip_scores = {}
        for pair in tqdm(pairs):
            frames = read_video_frames(pair["video_path"], args.skip_frames)
            if not frames:
                clip_scores[pair["task_id"]] = None
                continue
            product_img = Image.open(pair["product_img"]).convert("RGB")
            mean_sim, max_sim, std_sim = compute_clip_i(
                product_img, frames, model, preprocess, device)
            clip_scores[pair["task_id"]] = {
                "mean": mean_sim, "max": max_sim, "std": std_sim,
                "product": os.path.basename(pair["product_img"]),
                "video": pair["video_path"],
            }
        with open(os.path.join(args.output_dir, "clip_i_scores.json"), "w") as f:
            json.dump(clip_scores, f, indent=2)
        # 汇总
        valid = [v["mean"] for v in clip_scores.values() if v]
        all_results["CLIP-I_mean"] = float(np.mean(valid)) if valid else 0
        all_results["CLIP-I_max"] = float(np.mean([v["max"] for v in clip_scores.values() if v])) if valid else 0
        print(f"CLIP-I  mean={all_results['CLIP-I_mean']:.4f}  max={all_results.get('CLIP-I_max',0):.4f}")

    # ---- DINO-I ----
    if "dino_i" in metrics_list:
        print("\n=== Computing DINO-I ===")
        model, preprocess = load_dino_model(device)
        dino_scores = {}
        for pair in tqdm(pairs):
            frames = read_video_frames(pair["video_path"], args.skip_frames)
            if not frames:
                dino_scores[pair["task_id"]] = None
                continue
            product_img = Image.open(pair["product_img"]).convert("RGB")
            mean_sim, max_sim, std_sim = compute_dino_i(
                product_img, frames, model, preprocess, device)
            dino_scores[pair["task_id"]] = {
                "mean": mean_sim, "max": max_sim, "std": std_sim,
            }
        with open(os.path.join(args.output_dir, "dino_i_scores.json"), "w") as f:
            json.dump(dino_scores, f, indent=2)
        valid = [v["mean"] for v in dino_scores.values() if v]
        all_results["DINO-I_mean"] = float(np.mean(valid)) if valid else 0
        all_results["DINO-I_max"] = float(np.mean([v["max"] for v in dino_scores.values() if v])) if valid else 0
        print(f"DINO-I  mean={all_results['DINO-I_mean']:.4f}  max={all_results.get('DINO-I_max',0):.4f}")

    # ---- VBench ----
    if "vbench" in metrics_list:
        print("\n=== Computing VBench metrics ===")
        video_paths = [p["video_path"] for p in pairs]
        try:
            vbench_scores = run_vbench_metrics(video_paths, args.output_dir, device)
            with open(os.path.join(args.output_dir, "vbench_scores.json"), "w") as f:
                json.dump(vbench_scores, f, indent=2)
            # 汇总
            for dim in ["subject_consistency", "background_consistency",
                         "motion_smoothness", "temporal_flickering",
                         "aesthetic_quality", "imaging_quality"]:
                vals = [s.get(dim) for s in vbench_scores.values() if s.get(dim) is not None]
                if vals:
                    all_results[f"VBench_{dim}"] = float(np.mean(vals))
                    print(f"VBench_{dim}: {all_results[f'VBench_{dim}']:.4f}")
        except ImportError:
            print("WARNING: vbench2_beta_i2v not installed. Skipping VBench metrics.")
            print("Install with: pip install vbench")

    # ---- 汇总报告 ----
    summary_path = os.path.join(args.output_dir, "summary.json")
    all_results["num_pairs"] = len(pairs)
    all_results["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(summary_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n=== Summary saved to {summary_path} ===")
    for k, v in sorted(all_results.items()):
        if isinstance(v, float):
            print(f"  {k:35s} {v:.4f}")


if __name__ == "__main__":
    main()
