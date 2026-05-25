#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

def load_manifest(eval_dir: Path):
    for name in ("eval_mapping.json", "eval.json", "manifest.json"):
        candidate = eval_dir / name
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
    return None


def scan_samples(eval_dir: Path):
    items = []
    image_exts = {".png", ".jpg", ".jpeg"}
    prompt_names = ["prompt.txt", "caption.txt", "text.txt"]
    for img_path in eval_dir.rglob("*"):
        if img_path.suffix.lower() not in image_exts:
            continue
        if "combined" not in img_path.name and "combined" not in str(img_path.parent):
            continue
        prompt_path = None
        for pname in prompt_names:
            candidate = img_path.parent / pname
            if candidate.exists():
                prompt_path = candidate
                break
        if prompt_path is None:
            continue
        text = prompt_path.read_text(encoding="utf-8").strip()
        if not text:
            continue
        items.append({
            "image_path": str(img_path.resolve()),
            "text": text,
            "seed_num": 1,
        })
    return items


def main():
    parser = argparse.ArgumentParser(description="Prepare PVTT eval dataset for FFGO inference")
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--batch_size", type=int, default=30)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    items = load_manifest(eval_dir)
    if items is None:
        items = scan_samples(eval_dir)

    if not items:
        raise RuntimeError("No eval samples found. Provide eval_mapping.json or prompt/combined files.")

    mapping_path = output_dir / "eval_mapping.json"
    mapping_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")

    batch_size = max(1, int(args.batch_size))
    for idx in range(0, len(items), batch_size):
        batch_id = idx // batch_size
        batch = items[idx:idx + batch_size]
        batch_path = output_dir / f"batch_{batch_id:03d}.json"
        batch_path.write_text(json.dumps(batch, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"Prepared {len(items)} samples into {output_dir}")


if __name__ == "__main__":
    main()
