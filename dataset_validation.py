"""
Dataset Validation & Deduplication Utility (dataset_validation.py)
------------------------------------------------------------------
Validates image datasets before training:
1. Checks image readability and minimum dimensions.
2. Detects corrupted or zero-byte files.
3. Detects blurry images via Laplacian variance.
4. Computes MD5 and perceptual dHash to detect exact & near-duplicate images
   and prevent train/validation/test data leakage.
5. Reports class distribution and balance warnings.
"""

import os
import json
import hashlib
import argparse
from collections import defaultdict
import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def compute_md5(file_path: str) -> str:
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash(img_bgr: np.ndarray, hash_size: int = 8) -> str:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = "".join("1" if v else "0" for v in diff.flatten())
    return f"{int(bits, 2):016x}"


def compute_blur_score(img_bgr: np.ndarray) -> float:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def validate_dataset_directory(dataset_root: str, blur_threshold: float = 15.0, report_path: str = None) -> dict:
    if not os.path.exists(dataset_root):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    splits = [d for d in ("train", "validation", "test") if os.path.isdir(os.path.join(dataset_root, d))]
    if not splits:
        splits = [""]

    md5_seen = {}
    dhash_seen = {}
    corrupted_files = []
    blurry_files = []
    exact_duplicates = []
    near_duplicates = []
    cross_split_leakage = []
    class_counts = defaultdict(lambda: defaultdict(int))
    total_valid = 0
    total_scanned = 0

    for split in splits:
        split_dir = os.path.join(dataset_root, split) if split else dataset_root
        classes = sorted(
            d for d in os.listdir(split_dir)
            if os.path.isdir(os.path.join(split_dir, d))
        )
        for cls in classes:
            cls_dir = os.path.join(split_dir, cls)
            for fname in sorted(os.listdir(cls_dir)):
                ext = os.path.splitext(fname)[1].lower()
                if ext not in IMAGE_EXTENSIONS:
                    continue
                fpath = os.path.join(cls_dir, fname)
                total_scanned += 1

                if os.path.getsize(fpath) == 0:
                    corrupted_files.append({"path": fpath, "reason": "zero_bytes"})
                    continue

                img = cv2.imread(fpath)
                if img is None or img.size == 0 or img.shape[0] < 32 or img.shape[1] < 32:
                    corrupted_files.append({"path": fpath, "reason": "unreadable_or_too_small"})
                    continue

                total_valid += 1
                class_counts[split or "all"][cls] += 1

                blur = compute_blur_score(img)
                if blur < blur_threshold:
                    blurry_files.append({"path": fpath, "laplacian_var": round(blur, 2)})

                md5 = compute_md5(fpath)
                if md5 in md5_seen:
                    prev_split, prev_path = md5_seen[md5]
                    exact_duplicates.append({"path": fpath, "duplicate_of": prev_path})
                    if prev_split != split:
                        cross_split_leakage.append({
                            "type": "exact_md5",
                            "split_a": prev_split,
                            "path_a": prev_path,
                            "split_b": split,
                            "path_b": fpath,
                        })
                else:
                    md5_seen[md5] = (split, fpath)

                dh = compute_dhash(img)
                if dh in dhash_seen:
                    prev_split, prev_path = dhash_seen[dh]
                    near_duplicates.append({"path": fpath, "near_duplicate_of": prev_path})
                    if prev_split != split:
                        cross_split_leakage.append({
                            "type": "perceptual_dhash",
                            "split_a": prev_split,
                            "path_a": prev_path,
                            "split_b": split,
                            "path_b": fpath,
                        })
                else:
                    dhash_seen[dh] = (split, fpath)

    # Check class imbalance per split
    imbalance_warnings = []
    for split, counts in class_counts.items():
        if not counts:
            continue
        vals = list(counts.values())
        min_c, max_c = min(vals), max(vals)
        if min_c > 0 and max_c / min_c > 2.0:
            imbalance_warnings.append(
                f"Split '{split}' has class imbalance: min={min_c}, max={max_c} (ratio {max_c/min_c:.2f}x)"
            )

    report = {
        "dataset_root": dataset_root,
        "total_scanned": total_scanned,
        "total_valid": total_valid,
        "corrupted_count": len(corrupted_files),
        "blurry_count": len(blurry_files),
        "exact_duplicate_count": len(exact_duplicates),
        "near_duplicate_count": len(near_duplicates),
        "cross_split_leakage_count": len(cross_split_leakage),
        "class_distribution": {k: dict(v) for k, v in class_counts.items()},
        "imbalance_warnings": imbalance_warnings,
        "corrupted_files": corrupted_files[:50],
        "cross_split_leakage": cross_split_leakage[:50],
    }

    if report_path:
        os.makedirs(os.path.dirname(report_path), exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="Validate and audit a food image dataset.")
    parser.add_argument("--dir", required=True, help="Root dataset directory (containing train/validation/test)")
    parser.add_argument("--report", default=None, help="Optional JSON output path")
    parser.add_argument("--blur-threshold", type=float, default=15.0)
    args = parser.parse_args()

    rep = validate_dataset_directory(args.dir, blur_threshold=args.blur_threshold, report_path=args.report)
    print(json.dumps({
        k: v for k, v in rep.items()
        if k not in ("corrupted_files", "cross_split_leakage")
    }, indent=2))


if __name__ == "__main__":
    main()
