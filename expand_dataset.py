"""
Multi-Category Dataset Expansion & Organization Script (expand_dataset.py)
--------------------------------------------------------------------------
1. Uses existing real-world food images from C241-PS021/Fruits-Vegetables-Dataset
   (10 classes: Apple, Banana, Mango, Orange, Strawberry, Capsicum, Carrot, Cucumber, Potato, Tomato).
2. Downloads 13 additional food classes from Horea94/Fruit-Images-Dataset (Fruits-360):
   - Fruits: Grapes, Guava, Lemon, Papaya, Pineapple, Pomegranate, Watermelon
   - Vegetables: Beetroot, Brinjal, Cauliflower, Ginger, Onion
   - Grains: Corn
3. Organizes all 23 classes into:
   dataset/{train,validation,test}/{fruits,vegetables,grains}/{FoodItem}/
   with MD5 deduplication, corrupted-image filtering, and balanced class caps.
"""

import os
import json
import shutil
import random
import hashlib
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_C241_DIR = os.path.join(BASE_DIR, "datasets_raw", "Fruits-Vegetables-Dataset-main", "split_dataset")
RAW_F360_DIR = os.path.join(BASE_DIR, "datasets_raw", "fruits360_subset")
OUT_DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Map target food item -> (category_folder, [Fruits-360 folder names])
F360_CLASS_MAP = {
    "Grapes": ("fruits", ["Grape Blue", "Grape Pink", "Grape White"]),
    "Guava": ("fruits", ["Guava"]),
    "Lemon": ("fruits", ["Lemon", "Lemon Meyer"]),
    "Papaya": ("fruits", ["Papaya"]),
    "Pineapple": ("fruits", ["Pineapple", "Pineapple Mini"]),
    "Pomegranate": ("fruits", ["Pomegranate"]),
    "Watermelon": ("fruits", ["Watermelon"]),
    "Beetroot": ("vegetables", ["Beetroot"]),
    "Brinjal": ("vegetables", ["Eggplant"]),
    "Cauliflower": ("vegetables", ["Cauliflower"]),
    "Ginger": ("vegetables", ["Ginger Root"]),
    "Onion": ("vegetables", ["Onion Red", "Onion White"]),
    "Corn": ("grains", ["Corn", "Corn Husk"]),
}

C241_CLASS_MAP = {
    "Apple": "fruits",
    "Banana": "fruits",
    "Mango": "fruits",
    "Orange": "fruits",
    "Strawberry": "fruits",
    "Bellpepper": "vegetables",  # Mapped to Capsicum
    "Carrot": "vegetables",
    "Cucumber": "vegetables",
    "Potato": "vegetables",
    "Tomato": "vegetables",
}

MAX_TRAIN_PER_CLASS = 300
MAX_VAL_PER_CLASS = 60
MAX_TEST_PER_CLASS = 90


def is_valid_image(fpath: str) -> bool:
    if not os.path.exists(fpath) or os.path.getsize(fpath) == 0:
        return False
    img = cv2.imread(fpath)
    return img is not None and img.size > 0 and img.shape[0] >= 32 and img.shape[1] >= 32


def file_md5(fpath: str) -> str:
    h = hashlib.md5()
    with open(fpath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_f360_split(split_name: str, folder_name: str, target_dir: str, limit: int):
    os.makedirs(target_dir, exist_ok=True)
    api_url = (
        f"https://api.github.com/repos/Horea94/Fruit-Images-Dataset/contents/"
        f"{urllib.parse.quote(split_name)}/{urllib.parse.quote(folder_name)}"
    )
    resp = requests.get(api_url, timeout=30)
    if resp.status_code != 200:
        print(f"[WARNING] Could not list {split_name}/{folder_name}: HTTP {resp.status_code}")
        return 0
    items = [x for x in resp.json() if x.get("type") == "file" and x.get("download_url")]
    items = items[:limit]

    def _fetch(item):
        out_path = os.path.join(target_dir, item["name"])
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return True
        r = requests.get(item["download_url"], timeout=30)
        if r.status_code == 200:
            with open(out_path, "wb") as f:
                f.write(r.content)
            return True
        return False

    ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(_fetch, it) for it in items]
        for fu in as_completed(futs):
            if fu.result():
                ok += 1
    return ok


def download_f360_subset():
    print("[1/3] Downloading 13 additional food classes from Fruits-360...")
    for food_name, (cat, folders) in F360_CLASS_MAP.items():
        per_folder_train = max(40, (MAX_TRAIN_PER_CLASS + MAX_VAL_PER_CLASS) // len(folders))
        per_folder_test = max(20, MAX_TEST_PER_CLASS // len(folders))
        for fld in folders:
            n_tr = download_f360_split(
                "Training", fld, os.path.join(RAW_F360_DIR, "Training", food_name, fld), per_folder_train
            )
            n_te = download_f360_split(
                "Test", fld, os.path.join(RAW_F360_DIR, "Test", food_name, fld), per_folder_test
            )
            print(f"  {food_name} ({fld}): {n_tr} train/val, {n_te} test")


def build_unified_dataset(seed: int = 42):
    print("[2/3] Organizing unified dataset/ into fruits, vegetables, grains...")
    rng = random.Random(seed)
    if os.path.exists(OUT_DATASET_DIR):
        shutil.rmtree(OUT_DATASET_DIR)

    seen_hashes = set()
    summary = {"train": {}, "validation": {}, "test": {}}

    def _copy_list(files, split_name, category, food_name):
        dst_dir = os.path.join(OUT_DATASET_DIR, split_name, category, food_name)
        os.makedirs(dst_dir, exist_ok=True)
        added = 0
        for idx, src in enumerate(files):
            if not is_valid_image(src):
                continue
            md5 = file_md5(src)
            if md5 in seen_hashes:
                continue
            seen_hashes.add(md5)
            ext = os.path.splitext(src)[1].lower() or ".jpg"
            shutil.copy2(src, os.path.join(dst_dir, f"{food_name}_{split_name}_{idx:04d}{ext}"))
            added += 1
        summary[split_name][f"{category}/{food_name}"] = added

    # A) Process C241-PS021 (10 existing classes, balanced)
    for raw_food, category in C241_CLASS_MAP.items():
        food_name = "Capsicum" if raw_food == "Bellpepper" else raw_food
        test_files = []
        train_files = []
        for prefix in ("Fresh", "Rotten"):
            te_dir = os.path.join(RAW_C241_DIR, "test", f"{prefix}{raw_food}")
            if os.path.isdir(te_dir):
                test_files.extend(os.path.join(te_dir, f) for f in sorted(os.listdir(te_dir)))
            tr_dir = os.path.join(RAW_C241_DIR, "train", f"{prefix}{raw_food}")
            if os.path.isdir(tr_dir):
                train_files.extend(os.path.join(tr_dir, f) for f in sorted(os.listdir(tr_dir)))

        rng.shuffle(test_files)
        rng.shuffle(train_files)
        test_sel = test_files[:MAX_TEST_PER_CLASS]
        val_sel = train_files[:MAX_VAL_PER_CLASS]
        tr_sel = train_files[MAX_VAL_PER_CLASS:MAX_VAL_PER_CLASS + MAX_TRAIN_PER_CLASS]

        _copy_list(test_sel, "test", category, food_name)
        _copy_list(val_sel, "validation", category, food_name)
        _copy_list(tr_sel, "train", category, food_name)

    # B) Process Fruits-360 (13 new classes)
    for food_name, (category, folders) in F360_CLASS_MAP.items():
        test_files = []
        train_files = []
        for fld in folders:
            te_dir = os.path.join(RAW_F360_DIR, "Test", food_name, fld)
            if os.path.isdir(te_dir):
                test_files.extend(os.path.join(te_dir, f) for f in sorted(os.listdir(te_dir)))
            tr_dir = os.path.join(RAW_F360_DIR, "Training", food_name, fld)
            if os.path.isdir(tr_dir):
                train_files.extend(os.path.join(tr_dir, f) for f in sorted(os.listdir(tr_dir)))

        rng.shuffle(test_files)
        rng.shuffle(train_files)
        test_sel = test_files[:MAX_TEST_PER_CLASS]
        val_sel = train_files[:MAX_VAL_PER_CLASS]
        tr_sel = train_files[MAX_VAL_PER_CLASS:MAX_VAL_PER_CLASS + MAX_TRAIN_PER_CLASS]

        _copy_list(test_sel, "test", category, food_name)
        _copy_list(val_sel, "validation", category, food_name)
        _copy_list(tr_sel, "train", category, food_name)

    print("[3/3] Dataset organization complete!")
    with open(os.path.join(BASE_DIR, "models", "dataset_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Total classes: {len(summary['train'])}")


if __name__ == "__main__":
    download_f360_subset()
    build_unified_dataset()
