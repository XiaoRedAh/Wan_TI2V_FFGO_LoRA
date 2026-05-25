#!/usr/bin/env python3
"""
Prepare unified training data for FFGO LoRA.

- Copies official samples as-is.
- Resizes custom samples to target resolution.
- Writes train_data.json in output_dir and optional manifest.
"""

import argparse
import json
import os
import shutil

import cv2
import numpy as np
from PIL import Image


def resize_video(input_path, output_path, width, height, max_frames=81):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {input_path}")

    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        raise RuntimeError(f"No frames read from {input_path}")

    src_h, src_w = frames[0].shape[:2]
    scale = min(width / src_w, height / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))
    pad_left = (width - new_w) // 2
    pad_top = (height - new_h) // 2

    resized_frames = []
    for frame in frames:
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
        canvas = np.zeros((height, width, 3), dtype=np.uint8)
        canvas[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = resized
        resized_frames.append(canvas)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, 24, (width, height))
    for frame in resized_frames:
        writer.write(frame)
    writer.release()


def resize_image(input_path, output_path, width, height):
    img = Image.open(input_path).convert("RGB")
    ratio = min(width / img.width, height / img.height)
    new_w = max(1, int(img.width * ratio))
    new_h = max(1, int(img.height * ratio))
    img_resized = img.resize((new_w, new_h), Image.LANCZOS)

    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    px = (width - new_w) // 2
    py = (height - new_h) // 2
    canvas.paste(img_resized, (px, py))
    canvas.save(output_path)


def verify_video(video_path, expected_frames=81):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return False, "cannot open"
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frames == expected_frames, f"{w}x{h}, {frames} frames"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    default_output = os.path.join(repo_root, "data", "prepared", "training")
    default_manifest = os.path.join(repo_root, "data", "manifests", "train_data.json")

    parser = argparse.ArgumentParser(description="Prepare unified training data for FFGO")
    parser.add_argument("--official_dir", help="Official training dataset directory")
    parser.add_argument("--custom_dir", help="Custom training dataset directory")
    parser.add_argument("--output_dir", default=default_output, help="Output dataset directory")
    parser.add_argument("--manifest_path", default=default_manifest, help="Manifest output path")
    parser.add_argument("--resize", default="832x480", help="Target WxH, default 832x480")
    parser.add_argument("--max_frames", type=int, default=81, help="Max frames per video")
    args = parser.parse_args()

    if not args.official_dir and not args.custom_dir:
        raise ValueError("At least one of --official_dir or --custom_dir is required")

    target_w, target_h = map(int, args.resize.split("x"))
    video_dir = os.path.join(args.output_dir, "videos")
    image_dir = os.path.join(args.output_dir, "combined_images")
    os.makedirs(video_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)

    all_entries = []
    errors = []

    if args.official_dir:
        official_meta = os.path.join(args.official_dir, "train_data.json")
        official_data = load_json(official_meta)
        for entry in official_data:
            src_video = os.path.join(args.official_dir, entry["file_path"])
            src_image = entry["image_path"]
            orig_video_name = entry["file_path"].split("/")[-1]
            video_id = orig_video_name.replace(".mp4", "")

            dst_video_name = f"official_{video_id}.mp4"
            dst_image_name = f"official_video_{video_id}_combined.png"

            dst_video = os.path.join(video_dir, dst_video_name)
            dst_image = os.path.join(image_dir, dst_image_name)

            if not os.path.exists(src_video):
                errors.append(f"official {orig_video_name}: video not found")
                continue
            if not os.path.exists(src_image):
                errors.append(f"official {orig_video_name}: image not found")
                continue

            shutil.copy2(src_video, dst_video)
            shutil.copy2(src_image, dst_image)

            ok, info = verify_video(dst_video, expected_frames=args.max_frames)
            if not ok:
                print(f"WARNING: official {orig_video_name} has unexpected specs: {info}")

            all_entries.append({
                "file_path": os.path.join("videos", dst_video_name),
                "text": entry["text"],
                "type": "video",
                "image_path": os.path.abspath(dst_image),
                "source": "official",
            })

    if args.custom_dir:
        custom_meta = os.path.join(args.custom_dir, "train_data.json")
        custom_data = load_json(custom_meta)
        for entry in custom_data:
            src_video = os.path.join(args.custom_dir, entry["file_path"])
            src_image = entry["image_path"]
            orig_video_name = entry["file_path"].split("/")[-1]
            video_id = orig_video_name.replace(".mp4", "")

            dst_video_name = f"custom_{video_id}.mp4"
            dst_image_name = f"custom_video_{video_id}_combined.png"

            dst_video = os.path.join(video_dir, dst_video_name)
            dst_image = os.path.join(image_dir, dst_image_name)

            if not os.path.exists(src_video):
                errors.append(f"custom {orig_video_name}: video not found")
                continue
            if not os.path.exists(src_image):
                errors.append(f"custom {orig_video_name}: image not found")
                continue

            resize_video(src_video, dst_video, target_w, target_h, max_frames=args.max_frames)
            resize_image(src_image, dst_image, target_w, target_h)

            ok, info = verify_video(dst_video, expected_frames=args.max_frames)
            if not ok:
                print(f"WARNING: custom {orig_video_name} has unexpected specs: {info}")

            all_entries.append({
                "file_path": os.path.join("videos", dst_video_name),
                "text": entry["text"],
                "type": "video",
                "image_path": os.path.abspath(dst_image),
                "source": "custom",
            })

    output_meta = os.path.join(args.output_dir, "train_data.json")
    write_json(output_meta, all_entries)

    if os.path.abspath(args.manifest_path) != os.path.abspath(output_meta):
        write_json(args.manifest_path, all_entries)

    if errors:
        print(f"Warnings ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")

    print("Done")
    print(f"  Samples: {len(all_entries)}")
    print(f"  Output:  {args.output_dir}")
    print(f"  Meta:    {output_meta}")
    print(f"  Manifest:{args.manifest_path}")


if __name__ == "__main__":
    main()
