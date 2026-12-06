"""
Dataset Preprocessing & Organization Pipeline (preprocess_dataset.py)
---------------------------------------------------------------------
Transforms raw labeled food datasets (such as C241-PS021/Fruits-Vegetables-Dataset)
into clean, deduplicated, leakage-free train / validation / test splits for:
1. Food Identification Model (dataset_recognition/) -> 10 food classes
2. Food Quality Classification Model (dataset_quality/) -> Fresh vs Rotten

Guarantees:
- Corrupted/unreadable images are skipped.
- Exact MD5 duplicates across splits are removed (preventing test leakage).
- Stratified 85% train / 15% validation split from raw train set; raw test set stays held out.
"""

import os
import re
import json
import shutil
import random
import hashlib
import argparse
import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def parse_folder_label(folder_name: str):
    """
    Parses class folders like 'FreshApple', 'RottenTomato', 'FreshBellpepper'
    into (quality_label, food_name).
    """
    m = re.match(r"^(Fresh|Rotten|Spoiled|Damaged|Defective)(.+)$", folder_name.strip())
    if not m:
        return None, None
    quality, food = m.group(1), m.group(2)
    return quality, food


def is_valid_image(fpath: str) -> bool:
    if os.path.getsize(fpath) == 0:
        return False
    img = cv2.imread(fpath)
    if img is None or img.size == 0:
        return False
    if img.shape[0] < 32 or img.shape[1] < 32:
        return False
    return True


def file_md5(fpath: str) -> str:
    h = hashlib.md5()
    with open(fpath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_datasets(
    raw_split_dir: str,
    recognition_out: str = "dataset_recognition",
    quality_out: str = "dataset_quality",
    val_ratio: float = 0.15,
    seed: int = 42,
):
    rng = random.Random(seed)
    raw_train = os.path.join(raw_split_dir, "train")
    raw_test = os.path.join(raw_split_dir, "test")

    if not os.path.isdir(raw_train) or not os.path.isdir(raw_test):
        raise FileNotFoundError(
            f"Expected 'train' and 'test' folders inside '{raw_split_dir}'"
        )

    for out_dir in (recognition_out, quality_out):
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        for sp in ("train", "validation", "test"):
            os.makedirs(os.path.join(out_dir, sp), exist_ok=True)

    seen_hashes = set()
    stats = {
        "skipped_corrupted": 0,
        "skipped_duplicate": 0,
        "recognition": {"train": 0, "validation": 0, "test": 0},
        "quality": {"train": 0, "validation": 0, "test": 0},
        "classes_recognition": set(),
        "classes_quality": set(),
    }

    # 1. Process held-out TEST set first so its hashes are reserved (zero leakage)
    for folder in sorted(os.listdir(raw_test)):
        folder_path = os.path.join(raw_test, folder)
        if not os.path.isdir(folder_path):
            continue
        quality, food = parse_folder_label(folder)
        if not quality or not food:
            continue

        stats["classes_recognition"].add(food)
        stats["classes_quality"].add(quality)

        rec_dst_dir = os.path.join(recognition_out, "test", food)
        qual_dst_dir = os.path.join(quality_out, "test", quality)
        os.makedirs(rec_dst_dir, exist_ok=True)
        os.makedirs(qual_dst_dir, exist_ok=True)

        for idx, fname in enumerate(sorted(os.listdir(folder_path))):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            src = os.path.join(folder_path, fname)
            if not is_valid_image(src):
                stats["skipped_corrupted"] += 1
                continue
            md5 = file_md5(src)
            if md5 in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(md5)

            ext = os.path.splitext(fname)[1].lower()
            out_name = f"{folder}_{idx:05d}{ext}"
            shutil.copy2(src, os.path.join(rec_dst_dir, out_name))
            shutil.copy2(src, os.path.join(qual_dst_dir, out_name))
            stats["recognition"]["test"] += 1
            stats["quality"]["test"] += 1

    # 2. Process TRAIN folder and split into train (85%) / validation (15%)
    for folder in sorted(os.listdir(raw_train)):
        folder_path = os.path.join(raw_train, folder)
        if not os.path.isdir(folder_path):
            continue
        quality, food = parse_folder_label(folder)
        if not quality or not food:
            continue

        stats["classes_recognition"].add(food)
        stats["classes_quality"].add(quality)

        valid_files = []
        for fname in sorted(os.listdir(folder_path)):
            if os.path.splitext(fname)[1].lower() not in IMAGE_EXTENSIONS:
                continue
            src = os.path.join(folder_path, fname)
            if not is_valid_image(src):
                stats["skipped_corrupted"] += 1
                continue
            md5 = file_md5(src)
            if md5 in seen_hashes:
                stats["skipped_duplicate"] += 1
                continue
            seen_hashes.add(md5)
            valid_files.append(src)

        rng.shuffle(valid_files)
        val_count = max(1, int(len(valid_files) * val_ratio))
        val_files = valid_files[:val_count]
        train_files = valid_files[val_count:]

        for split_name, file_list in (("train", train_files), ("validation", val_files)):
            rec_dst_dir = os.path.join(recognition_out, split_name, food)
            qual_dst_dir = os.path.join(quality_out, split_name, quality)
            os.makedirs(rec_dst_dir, exist_ok=True)
            os.makedirs(qual_dst_dir, exist_ok=True)

            for idx, src in enumerate(file_list):
                ext = os.path.splitext(src)[1].lower()
                out_name = f"{folder}_{split_name}_{idx:05d}{ext}"
                shutil.copy2(src, os.path.join(rec_dst_dir, out_name))
                shutil.copy2(src, os.path.join(qual_dst_dir, out_name))
                stats["recognition"][split_name] += 1
                stats["quality"][split_name] += 1

    stats["classes_recognition"] = sorted(stats["classes_recognition"])
    stats["classes_quality"] = sorted(stats["classes_quality"])
    return stats


def main():
    parser = argparse.ArgumentParser(description="Preprocess and split food datasets.")
    parser.add_argument(
        "--raw-dir",
        default="datasets_raw/Fruits-Vegetables-Dataset-main/split_dataset",
        help="Path to raw split_dataset containing train/ and test/",
    )
    parser.add_argument("--recognition-out", default="dataset_recognition")
    parser.add_argument("--quality-out", default="dataset_quality")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    args = parser.parse_args()

    stats = prepare_datasets(
        args.raw_dir,
        recognition_out=args.recognition_out,
        quality_out=args.quality_out,
        val_ratio=args.val_ratio,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
