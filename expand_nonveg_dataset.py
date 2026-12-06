"""
Non-Vegetarian & Multi-Category Dataset Expansion (expand_nonveg_dataset.py)
----------------------------------------------------------------------------
Downloads real photographs for Poultry, Meat, Seafood, Eggs, Dairy, Grains,
and Bakery from:
1. Hugging Face `ethz/food101` (streaming real food photos)
2. Wikimedia Commons API (real raw/fresh meat, poultry, fish, prawns, crab, egg photos)

Validates all images with OpenCV, deduplicates via MD5, enforces minimum
sample threshold (>= 45 images/class) before activating a class in dataset/,
and splits cleanly into train / validation / test without leakage.
"""

import os
import io
import json
import time
import shutil
import random
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import requests
from PIL import Image
from datasets import load_dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_NONVEG_DIR = os.path.join(BASE_DIR, "datasets_raw", "nonveg")
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

FOOD101_TARGETS = {
    "chicken_wings": ("poultry", "Chicken_Wings"),
    "chicken_curry": ("poultry", "Cooked_Chicken"),
    "steak": ("meat", "Cooked_Meat"),
    "pork_chop": ("meat", "Pork"),
    "grilled_salmon": ("seafood", "Salmon"),
    "tuna_tartare": ("seafood", "Tuna"),
    "fried_rice": ("grains", "Rice"),
    "garlic_bread": ("bakery", "Bread"),
    "cheese_plate": ("dairy", "Cheese"),
}

WIKIMEDIA_TARGETS = {
    ("poultry", "Raw_Chicken"): ["raw chicken meat", "chicken carcass raw", "raw chicken cuts"],
    ("poultry", "Chicken_Breast"): ["raw chicken breast", "chicken breast fillet"],
    ("poultry", "Chicken_Drumstick"): ["chicken drumsticks", "raw chicken legs"],
    ("meat", "Raw_Mutton"): ["raw mutton", "raw lamb meat", "lamb chops raw"],
    ("meat", "Raw_Beef"): ["raw beef", "raw beef steak", "raw beef meat"],
    ("meat", "Minced_Meat"): ["minced meat", "ground beef raw", "mince meat"],
    ("seafood", "Raw_Fish"): ["raw fish market", "fresh whole fish", "raw fish fillet"],
    ("seafood", "Prawns"): ["raw prawns", "fresh shrimp seafood", "prawns market"],
    ("seafood", "Crab"): ["fresh crab seafood", "raw crab", "blue crab"],
    ("seafood", "Lobster"): ["fresh lobster", "raw lobster seafood"],
    ("eggs", "Raw_Egg"): ["chicken eggs", "raw egg yolk", "brown eggs"],
    ("eggs", "Boiled_Egg"): ["boiled egg", "hard boiled eggs"],
    ("eggs", "Fried_Egg"): ["fried egg", "sunny side up egg"],
}

MAX_PER_CLASS_FOOD101 = 200
MAX_PER_CLASS_WIKI = 90
MIN_REQUIRED_IMAGES = 45
HEADERS = {"User-Agent": "UniversalFoodQualityInspection/1.0 (academic-project)"}


def md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def save_valid_rgb(img_bytes: bytes, out_path: str) -> bool:
    try:
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0 or img.shape[0] < 48 or img.shape[1] < 48:
            return False
        with open(out_path, "wb") as f:
            f.write(img_bytes)
        return True
    except Exception:
        return False


def fetch_food101_subset():
    print("[1/3] Streaming real food photos from ethz/food101...")
    ds = load_dataset("ethz/food101", split="train", streaming=True)
    label_names = ds.features["label"].names
    target_indices = {
        label_names.index(k): v for k, v in FOOD101_TARGETS.items() if k in label_names
    }
    counts = {v[1]: 0 for v in target_indices.values()}
    seen_md5 = set()

    for idx, sample in enumerate(ds):
        lbl = sample["label"]
        if lbl not in target_indices:
            continue
        cat, food_name = target_indices[lbl]
        if counts[food_name] >= MAX_PER_CLASS_FOOD101:
            if all(c >= MAX_PER_CLASS_FOOD101 for c in counts.values()):
                break
            continue

        pil_img = sample["image"].convert("RGB")
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=92)
        b = buf.getvalue()
        h = md5_bytes(b)
        if h in seen_md5:
            continue
        seen_md5.add(h)

        out_dir = os.path.join(RAW_NONVEG_DIR, cat, food_name)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"f101_{food_name}_{counts[food_name]:04d}.jpg")
        if save_valid_rgb(b, out_path):
            counts[food_name] += 1

    print("  Food-101 fetched:", counts)


def _search_wikimedia(query: str, limit: int = 40) -> list[str]:
    urls = []
    try:
        r = requests.get(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": f"{query} filetype:bitmap",
                "gsrnamespace": 6,
                "gsrlimit": limit,
                "prop": "imageinfo",
                "iiprop": "url|mime",
                "iiurlwidth": 320,
                "format": "json",
            },
            headers=HEADERS,
            timeout=20,
        )
        if r.status_code != 200:
            return urls
        pages = r.json().get("query", {}).get("pages", {})
        for p in pages.values():
            info = (p.get("imageinfo") or [{}])[0]
            mime = info.get("mime", "")
            u = info.get("thumburl") or info.get("url")
            if u and ("jpeg" in mime or "png" in mime):
                urls.append(u)
    except Exception:
        pass
    return urls


def fetch_wikimedia_subset():
    print("[2/3] Fetching raw meat, poultry, seafood & egg photos from Wikimedia Commons...")
    seen_md5 = set()

    for (cat, food_name), queries in WIKIMEDIA_TARGETS.items():
        out_dir = os.path.join(RAW_NONVEG_DIR, cat, food_name)
        os.makedirs(out_dir, exist_ok=True)
        existing = [f for f in os.listdir(out_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
        if len(existing) >= MAX_PER_CLASS_WIKI:
            print(f"  {cat}/{food_name}: {len(existing)} (cached)")
            continue

        candidate_urls = []
        for q in queries:
            candidate_urls.extend(_search_wikimedia(q, limit=40))
            time.sleep(0.2)
        candidate_urls = list(dict.fromkeys(candidate_urls))[: MAX_PER_CLASS_WIKI + 30]

        def _dl(u):
            try:
                resp = requests.get(u, headers=HEADERS, timeout=15)
                if resp.status_code == 200:
                    return resp.content
            except Exception:
                pass
            return None

        saved = len(existing)
        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_dl, u) for u in candidate_urls]
            for fu in as_completed(futs):
                if saved >= MAX_PER_CLASS_WIKI:
                    break
                b = fu.result()
                if not b:
                    continue
                h = md5_bytes(b)
                if h in seen_md5:
                    continue
                seen_md5.add(h)
                out_path = os.path.join(out_dir, f"wiki_{food_name}_{saved:04d}.jpg")
                if save_valid_rgb(b, out_path):
                    saved += 1
        print(f"  {cat}/{food_name}: {saved} valid images")


def merge_into_dataset(seed: int = 42):
    print("[3/3] Merging verified non-veg classes into dataset/{train,validation,test}/...")
    rng = random.Random(seed)
    report = {"activated": {}, "insufficient": {}}

    for cat in sorted(os.listdir(RAW_NONVEG_DIR)):
        cat_dir = os.path.join(RAW_NONVEG_DIR, cat)
        if not os.path.isdir(cat_dir):
            continue
        for food_name in sorted(os.listdir(cat_dir)):
            fdir = os.path.join(cat_dir, food_name)
            if not os.path.isdir(fdir):
                continue
            files = [
                os.path.join(fdir, f)
                for f in sorted(os.listdir(fdir))
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ]
            if len(files) < MIN_REQUIRED_IMAGES:
                report["insufficient"][f"{cat}/{food_name}"] = len(files)
                continue

            rng.shuffle(files)
            n = len(files)
            n_test = max(8, int(n * 0.18))
            n_val = max(7, int(n * 0.15))
            test_files = files[:n_test]
            val_files = files[n_test : n_test + n_val]
            train_files = files[n_test + n_val :]

            for sp, flist in [("train", train_files), ("validation", val_files), ("test", test_files)]:
                dst_dir = os.path.join(DATASET_DIR, sp, cat, food_name)
                if os.path.exists(dst_dir):
                    shutil.rmtree(dst_dir)
                os.makedirs(dst_dir, exist_ok=True)
                for idx, src in enumerate(flist):
                    shutil.copy2(src, os.path.join(dst_dir, f"{food_name}_{sp}_{idx:04d}.jpg"))

            report["activated"][f"{cat}/{food_name}"] = {
                "train": len(train_files),
                "validation": len(val_files),
                "test": len(test_files),
                "total": n,
            }

    out_rep = os.path.join(BASE_DIR, "models", "nonveg_dataset_report.json")
    with open(out_rep, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Merge report:", json.dumps(report, indent=2))


if __name__ == "__main__":
    os.makedirs(RAW_NONVEG_DIR, exist_ok=True)
    fetch_food101_subset()
    fetch_wikimedia_subset()
    merge_into_dataset()
