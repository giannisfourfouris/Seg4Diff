"""
Extract a subset of already-generated images+masks for a given train_pct.

Replicates the exact stratified sampling logic from coco_generate_and_segment.py
so you can create 1% or 5% directories from an existing 10% run without regenerating.

Usage:
    # See which images belong to 1% (dry run)
    python extract_subset.py \
        --metadata /path/to/metadata.json \
        --source_dir /path/to/seg4diff_coco \
        --target_pct 1.0 \
        --suffix lora --caption_index 0 \
        --dry_run

    # Actually copy them into a new directory
    python extract_subset.py \
        --metadata /path/to/metadata.json \
        --source_dir /path/to/seg4diff_coco \
        --target_pct 1.0 \
        --suffix lora --caption_index 0

    # Use symlinks instead of copies (saves disk space)
    python extract_subset.py \
        --metadata /path/to/metadata.json \
        --source_dir /path/to/seg4diff_coco \
        --target_pct 1.0 \
        --suffix lora --caption_index 0 \
        --symlink
"""

import argparse
import json
import random
import shutil
from pathlib import Path


def _stratified_sample(entries, pct, rng, caption_index=0):
    """Exact copy of the sampling logic from coco_generate_and_segment.py."""
    k = max(1, int(len(entries) * pct / 100))
    if k >= len(entries):
        return list(entries)

    def _get_classes(e):
        cc = e.get("caption_classes")
        if cc and caption_index < len(cc):
            return cc[caption_index].get("classes", [])
        return e.get("classes", [])

    uncovered = set()
    class_to_entries = {}
    for idx, e in enumerate(entries):
        for cls in _get_classes(e):
            uncovered.add(cls)
            class_to_entries.setdefault(cls, []).append(idx)

    selected_indices = set()

    while uncovered and len(selected_indices) < k:
        best_idx, best_gain = None, 0
        candidates = set()
        for cls in uncovered:
            candidates.update(class_to_entries.get(cls, []))
        for idx in candidates:
            if idx in selected_indices:
                continue
            gain = sum(1 for cls in _get_classes(entries[idx]) if cls in uncovered)
            if gain > best_gain:
                best_gain = gain
                best_idx = idx
        if best_idx is None:
            break
        selected_indices.add(best_idx)
        for cls in _get_classes(entries[best_idx]):
            uncovered.discard(cls)

    remaining_indices = [i for i in range(len(entries)) if i not in selected_indices]
    fill_count = k - len(selected_indices)
    if fill_count > 0 and remaining_indices:
        selected_indices.update(rng.sample(remaining_indices, min(fill_count, len(remaining_indices))))

    return [entries[i] for i in sorted(selected_indices)]


def get_sampled_ids(metadata, train_pct, caption_index, sample_seed):
    """Run the same filtering+sampling as coco_generate_and_segment.py."""
    ci = caption_index

    def _has_classes(e):
        cc = e.get("caption_classes")
        if cc and ci < len(cc):
            return bool(cc[ci].get("classes"))
        return bool(e.get("classes"))

    train_all = [e for e in metadata if e.get("split") == "train"]
    train_entries = [e for e in train_all if _has_classes(e)]

    rng = random.Random(sample_seed)
    sampled = _stratified_sample(train_entries, train_pct, rng, caption_index)

    return [Path(e["image"]).stem for e in sampled]


def main():
    parser = argparse.ArgumentParser(description="Extract a subset from existing generated images")
    parser.add_argument("--metadata", required=True, help="Path to metadata.json")
    parser.add_argument("--source_dir", required=True,
                        help="Root dir containing generated_images_*/generated_masks_* (e.g. seg4diff_coco)")
    parser.add_argument("--target_pct", type=float, required=True,
                        help="Target train percentage (e.g. 1.0 for 1%%)")
    parser.add_argument("--suffix", default="lora", choices=["lora", "base"],
                        help="Model suffix (default: lora)")
    parser.add_argument("--caption_index", type=int, default=0)
    parser.add_argument("--sample_seed", type=int, default=42)
    parser.add_argument("--output_dir", default=None,
                        help="Output root dir (default: source_dir with _<pct>pct appended)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Only print what would be copied, don't copy")
    parser.add_argument("--symlink", action="store_true",
                        help="Create symlinks instead of copies (saves disk space)")
    parser.add_argument("--save_ids", default=None,
                        help="Save sampled image IDs to a text file")
    args = parser.parse_args()

    with open(args.metadata) as f:
        metadata = json.load(f)

    image_ids = get_sampled_ids(metadata, args.target_pct, args.caption_index, args.sample_seed)
    pct_str = f"{args.target_pct:g}"
    print(f"Target {pct_str}% -> {len(image_ids)} images (seed={args.sample_seed})")

    if args.save_ids:
        with open(args.save_ids, "w") as f:
            f.write("\n".join(image_ids) + "\n")
        print(f"Saved {len(image_ids)} image IDs to {args.save_ids}")

    source = Path(args.source_dir)
    ci = args.caption_index
    sfx = args.suffix
    src_images = source / f"generated_images_{sfx}_c{ci}" / "train2017"
    src_masks = source / f"generated_masks_{sfx}_c{ci}" / "train2017"

    if args.output_dir:
        out_root = Path(args.output_dir)
    else:
        out_root = source.parent / f"{source.name}_{pct_str}pct"

    dst_images = out_root / f"generated_images_{sfx}_c{ci}" / "train2017"
    dst_masks = out_root / f"generated_masks_{sfx}_c{ci}" / "train2017"

    found, missing = 0, 0
    missing_ids = []

    for img_id in image_ids:
        img_file = src_images / f"{img_id}.jpg"
        mask_file = src_masks / f"{img_id}_instanceTrainIds.png"

        if img_file.exists() and mask_file.exists():
            found += 1
        else:
            missing += 1
            missing_ids.append(img_id)
            if not args.dry_run:
                what_missing = []
                if not img_file.exists():
                    what_missing.append("image")
                if not mask_file.exists():
                    what_missing.append("mask")
                print(f"  MISSING ({', '.join(what_missing)}): {img_id}")

    print(f"\nFound: {found}/{len(image_ids)} | Missing: {missing}/{len(image_ids)}")

    if args.dry_run:
        print(f"\n[DRY RUN] Would copy {found} images+masks to {out_root}")
        if missing_ids:
            print(f"  {missing} images need regeneration.")
            print(f"  Missing IDs: {missing_ids[:10]}{'...' if len(missing_ids) > 10 else ''}")
        return

    dst_images.mkdir(parents=True, exist_ok=True)
    dst_masks.mkdir(parents=True, exist_ok=True)

    copied = 0
    for img_id in image_ids:
        img_src = src_images / f"{img_id}.jpg"
        mask_src = src_masks / f"{img_id}_instanceTrainIds.png"

        if not (img_src.exists() and mask_src.exists()):
            continue

        img_dst = dst_images / img_src.name
        mask_dst = dst_masks / mask_src.name

        if args.symlink:
            img_dst.symlink_to(img_src.resolve())
            mask_dst.symlink_to(mask_src.resolve())
        else:
            shutil.copy2(img_src, img_dst)
            shutil.copy2(mask_src, mask_dst)
        copied += 1

    print(f"\n{'Symlinked' if args.symlink else 'Copied'} {copied} image+mask pairs to:")
    print(f"  Images: {dst_images}")
    print(f"  Masks:  {dst_masks}")

    if missing_ids:
        missing_file = out_root / "missing_ids.txt"
        with open(missing_file, "w") as f:
            f.write("\n".join(missing_ids) + "\n")
        print(f"\n{len(missing_ids)} images missing from the 10% run.")
        print(f"  IDs saved to: {missing_file}")
        print(f"  To generate only those, run:")
        print(f"    python coco_generate_and_segment.py \\")
        print(f"      --metadata {args.metadata} \\")
        print(f"      --output_dir {out_root} \\")
        print(f"      --load_sample {missing_file} \\")
        print(f"      --caption_index {ci} \\")
        print(f"      --resolution 512 --device cuda:1 \\")
        print(f"      --lora_weights lora_weights/coco/lora_weights.pth")


if __name__ == "__main__":
    main()
