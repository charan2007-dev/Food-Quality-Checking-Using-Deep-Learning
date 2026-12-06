"""
Continuous Learning & Model Versioning Manager (learning_manager.py)
--------------------------------------------------------------------
Implements the complete verified feedback-to-training pipeline:
1. Collects ONLY feedback with status == 'Approved' (never unverified feedback).
2. Validates each image (non-corrupted, >=32x32), checks MD5 hashes to remove
   duplicates and resolve conflicting labels (latest verified label wins), and
   archives verified pairs in verified_feedback_dataset/.
3. Mixes verified samples with a representative replay buffer from dataset/train
   (for 23-class Food Recognition) and dataset_quality/train (for Food Quality)
   to prevent catastrophic forgetting.
4. Fine-tunes candidate models with exact training-matched preprocessing.
5. Evaluates candidate models on held-out test sets BEFORE promotion.
6. Promotes candidate only if it passes evaluation criteria (>= baseline - 0.5%),
   saves an immutable version snapshot, updates models/evaluation_report.json,
   and reloads predictor.
7. Supports instant rollback to any saved model version snapshot.
"""

import os
import json
import shutil
import hashlib
import threading
from datetime import datetime, timezone

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import cv2
import tensorflow as tf

import database as db
from evaluate_models import evaluate_single_model
from train_food_recognition import make_tf_dataset, scan_hierarchical_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
BACKUPS_DIR = os.path.join(MODELS_DIR, "backups")
VERIFIED_FB_DIR = os.path.join(BASE_DIR, "verified_feedback_dataset")
RETRAIN_STAGING_DIR = os.path.join(BASE_DIR, "retrain_staging")

_training_lock = threading.Lock()


def _timestamp_tag() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _file_md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_valid_image(path: str) -> bool:
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    img = cv2.imread(path)
    return img is not None and img.size > 0 and img.shape[0] >= 32 and img.shape[1] >= 32


def save_version_snapshot(model_path: str, model_type: str, version_tag: str) -> str | None:
    if not os.path.exists(model_path):
        return None
    os.makedirs(BACKUPS_DIR, exist_ok=True)
    snap_path = os.path.join(BACKUPS_DIR, f"{model_type}_{version_tag}.keras")
    shutil.copy2(model_path, snap_path)
    return snap_path


def ensure_initial_versions_recorded():
    """Ensures baseline production models have an immutable snapshot in model_versions."""
    eval_path = os.path.join(MODELS_DIR, "evaluation_report.json")
    eval_data = {}
    if os.path.exists(eval_path):
        with open(eval_path, "r", encoding="utf-8") as f:
            eval_data = json.load(f)

    for m_type, fname, cls_file, eval_key in [
        ("recognition", "food_recognition_model.keras", "food_recognition_classes.json", "food_recognition"),
        ("quality", "food_quality_model.keras", "food_quality_classes.json", "food_quality"),
    ]:
        existing = db.list_model_versions(model_type=m_type)
        m_path = os.path.join(MODELS_DIR, fname)
        cls_path = os.path.join(MODELS_DIR, cls_file)
        if not existing and os.path.exists(m_path):
            snap = save_version_snapshot(m_path, m_type, "v_initial")
            classes = []
            if os.path.exists(cls_path):
                with open(cls_path, "r", encoding="utf-8") as f:
                    classes = [k for k, _ in sorted(json.load(f).items(), key=lambda x: int(x[1]))]
            ev = eval_data.get(eval_key, {})
            db.record_model_version(
                model_type=m_type,
                version_tag="v_initial",
                model_path=m_path,
                backup_path=snap,
                accuracy=ev.get("accuracy"),
                f1_score=ev.get("f1_weighted"),
                samples_trained=ev.get("samples", 0),
                dataset_version="v1_base",
                supported_classes=classes,
                notes="Initial production baseline model",
                set_active=True,
            )


def _deduplicate_verified_feedback(approved_rows: list, label_key: str, allowed_classes: list) -> list:
    """
    Validates images and resolves duplicate/conflicting labels:
    Rows are ordered newest-first from DB, so first seen MD5 keeps the latest verified label.
    """
    seen_md5 = set()
    clean = []
    for row in approved_rows:
        target_label = row.get(label_key)
        src_img = row.get("image_path")
        if target_label not in allowed_classes or not _is_valid_image(src_img):
            continue
        md5 = _file_md5(src_img)
        if md5 in seen_md5:
            continue
        seen_md5.add(md5)
        clean.append((row, target_label, src_img))
    return clean


def _stage_recognition_training(
    approved_rows: list,
    allowed_classes: list,
    replay_per_class: int = 20,
    upsample_feedback: int = 8,
):
    """Builds replay + verified feedback path/label lists for 23-class Food Recognition."""
    clean_fb = _deduplicate_verified_feedback(approved_rows, "corrected_food", allowed_classes)
    if not clean_fb:
        return [], [], 0

    train_dir = os.path.join(BASE_DIR, "dataset", "train")
    staging_fb_dir = os.path.join(VERIFIED_FB_DIR, "recognition")
    os.makedirs(staging_fb_dir, exist_ok=True)

    # Collect replay samples from hierarchical dataset/train/<category>/<food>/
    tr_paths, tr_labels, _ = scan_hierarchical_split(train_dir, class_names=allowed_classes)
    per_cls = {i: [] for i in range(len(allowed_classes))}
    for p, l in zip(tr_paths, tr_labels):
        if len(per_cls[l]) < replay_per_class:
            per_cls[l].append(p)

    paths, labels = [], []
    for cls_idx, plist in per_cls.items():
        for p in plist:
            paths.append(p)
            labels.append(cls_idx)

    # Archive verified feedback images and upsample so fine-tuning adapts to corrections
    for row, target_label, src_img in clean_fb:
        cls_idx = allowed_classes.index(target_label)
        dst_cls = os.path.join(staging_fb_dir, target_label)
        os.makedirs(dst_cls, exist_ok=True)
        ext = os.path.splitext(src_img)[1] or ".jpg"
        dst_img = os.path.join(dst_cls, f"fb_{row['id']}{ext}")
        shutil.copy2(src_img, dst_img)
        for _ in range(upsample_feedback):
            paths.append(dst_img)
            labels.append(cls_idx)

    return paths, labels, len(clean_fb)


def _stage_quality_training(
    approved_rows: list,
    allowed_classes: list,
    replay_per_class: int = 40,
    upsample_feedback: int = 6,
):
    """Builds replay + verified feedback path/label lists for Food Quality."""
    clean_fb = _deduplicate_verified_feedback(approved_rows, "corrected_quality", allowed_classes)
    if not clean_fb:
        return [], [], 0

    train_dir = os.path.join(BASE_DIR, "dataset_quality", "train")
    staging_fb_dir = os.path.join(VERIFIED_FB_DIR, "quality")
    os.makedirs(staging_fb_dir, exist_ok=True)

    tr_paths, tr_labels, _ = scan_hierarchical_split(train_dir, class_names=allowed_classes)
    per_cls = {i: [] for i in range(len(allowed_classes))}
    for p, l in zip(tr_paths, tr_labels):
        if len(per_cls[l]) < replay_per_class:
            per_cls[l].append(p)

    paths, labels = [], []
    for cls_idx, plist in per_cls.items():
        for p in plist:
            paths.append(p)
            labels.append(cls_idx)

    for row, target_label, src_img in clean_fb:
        cls_idx = allowed_classes.index(target_label)
        dst_cls = os.path.join(staging_fb_dir, target_label)
        os.makedirs(dst_cls, exist_ok=True)
        ext = os.path.splitext(src_img)[1] or ".jpg"
        dst_img = os.path.join(dst_cls, f"fb_{row['id']}{ext}")
        shutil.copy2(src_img, dst_img)
        for _ in range(upsample_feedback):
            paths.append(dst_img)
            labels.append(cls_idx)

    return paths, labels, len(clean_fb)


def _finetune_candidate(
    base_model_path: str,
    class_names: list,
    train_paths: list,
    train_labels: list,
    val_dir: str,
    candidate_path: str,
    epochs: int = 2,
) -> float:
    train_ds = make_tf_dataset(train_paths, train_labels, len(class_names), batch_size=16, shuffle=True)
    va_paths, va_labels, _ = scan_hierarchical_split(val_dir, class_names=class_names)
    val_ds = make_tf_dataset(va_paths, va_labels, len(class_names), batch_size=32, shuffle=False)

    model = tf.keras.models.load_model(base_model_path)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    hist = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=0)
    model.save(candidate_path)
    val_acc = float(hist.history.get("val_accuracy", [0.0])[-1]) * 100.0
    return round(val_acc, 2)


def run_controlled_retraining(on_promoted_callback=None, min_approved: int = 1) -> dict:
    """
    Executes controlled retraining on approved feedback:
    - Archives verified samples & mixes replay buffer
    - Evaluates candidate vs production model on held-out test sets
    - Promotes only if candidate meets quality gate (>= baseline - 0.5%)
    - Records full version metadata + updates evaluation_report.json
    """
    if not _training_lock.acquire(blocking=False):
        return {"started": False, "message": "A retraining job is already running."}

    run_id = None
    try:
        ensure_initial_versions_recorded()
        approved = db.list_feedback(status="Approved", limit=500)
        if len(approved) < min_approved:
            return {
                "started": False,
                "message": f"Need at least {min_approved} approved feedback item(s); found {len(approved)}.",
            }

        run_id = db.create_training_run(feedback_samples_used=len(approved))
        tag = _timestamp_tag()

        rec_model_path = os.path.join(MODELS_DIR, "food_recognition_model.keras")
        rec_classes_path = os.path.join(MODELS_DIR, "food_recognition_classes.json")
        qual_model_path = os.path.join(MODELS_DIR, "food_quality_model.keras")
        qual_classes_path = os.path.join(MODELS_DIR, "food_quality_classes.json")

        rec_test_dir = os.path.join(BASE_DIR, "dataset", "test")
        qual_test_dir = os.path.join(BASE_DIR, "dataset_quality", "test")

        rec_before = evaluate_single_model(
            rec_model_path,
            rec_classes_path,
            rec_test_dir,
            os.path.join(MODELS_DIR, "food_recognition_cm.png"),
            "Food Identification (23 Classes) — Confusion Matrix",
        )
        qual_before = evaluate_single_model(
            qual_model_path,
            qual_classes_path,
            qual_test_dir,
            os.path.join(MODELS_DIR, "food_quality_cm.png"),
            "Food Quality — Confusion Matrix",
        )
        rec_acc_before = rec_before.get("accuracy", 0.0)
        qual_acc_before = qual_before.get("accuracy", 0.0)

        with open(rec_classes_path, "r", encoding="utf-8") as f:
            rec_classes = [k for k, _ in sorted(json.load(f).items(), key=lambda x: int(x[1]))]
        with open(qual_classes_path, "r", encoding="utf-8") as f:
            qual_classes = [k for k, _ in sorted(json.load(f).items(), key=lambda x: int(x[1]))]

        rec_paths, rec_labels, rec_fb_count = _stage_recognition_training(approved, rec_classes)
        qual_paths, qual_labels, qual_fb_count = _stage_quality_training(approved, qual_classes)

        rec_candidate = os.path.join(MODELS_DIR, f"candidate_rec_{tag}.keras")
        qual_candidate = os.path.join(MODELS_DIR, f"candidate_qual_{tag}.keras")

        rec_acc_after = rec_acc_before
        qual_acc_after = qual_acc_before
        promoted_any = False
        notes = []

        eval_report_path = os.path.join(MODELS_DIR, "evaluation_report.json")
        eval_report = {}
        if os.path.exists(eval_report_path):
            with open(eval_report_path, "r", encoding="utf-8") as f:
                eval_report = json.load(f)

        if rec_fb_count > 0:
            val_acc = _finetune_candidate(
                rec_model_path,
                rec_classes,
                rec_paths,
                rec_labels,
                os.path.join(BASE_DIR, "dataset", "validation"),
                rec_candidate,
                epochs=2,
            )
            rec_eval_cand = evaluate_single_model(
                rec_candidate,
                rec_classes_path,
                rec_test_dir,
                os.path.join(MODELS_DIR, "food_recognition_cm_cand.png"),
                "Candidate Food Identification — Confusion Matrix",
            )
            rec_acc_after = rec_eval_cand.get("accuracy", 0.0)
            if rec_acc_after >= rec_acc_before - 0.5:
                shutil.move(rec_candidate, rec_model_path)
                snap = save_version_snapshot(rec_model_path, "recognition", f"v_{tag}")
                cand_cm = os.path.join(MODELS_DIR, "food_recognition_cm_cand.png")
                if os.path.exists(cand_cm):
                    shutil.move(cand_cm, os.path.join(MODELS_DIR, "food_recognition_cm.png"))
                eval_report["food_recognition"] = rec_eval_cand
                db.record_model_version(
                    model_type="recognition",
                    version_tag=f"v_{tag}",
                    model_path=rec_model_path,
                    backup_path=snap,
                    val_accuracy=val_acc,
                    accuracy=rec_acc_after,
                    f1_score=rec_eval_cand.get("f1_weighted"),
                    samples_trained=len(rec_paths),
                    dataset_version=f"base+{rec_fb_count}fb",
                    supported_classes=rec_classes,
                    notes=f"Fine-tuned with {rec_fb_count} verified sample(s); test acc {rec_acc_before}% -> {rec_acc_after}%",
                )
                promoted_any = True
                notes.append(f"Recognition promoted ({rec_acc_before}% -> {rec_acc_after}%)")
            else:
                if os.path.exists(rec_candidate):
                    os.remove(rec_candidate)
                notes.append(f"Recognition rejected ({rec_acc_before}% -> {rec_acc_after}%)")

        if qual_fb_count > 0:
            val_acc = _finetune_candidate(
                qual_model_path,
                qual_classes,
                qual_paths,
                qual_labels,
                os.path.join(BASE_DIR, "dataset_quality", "validation"),
                qual_candidate,
                epochs=2,
            )
            qual_eval_cand = evaluate_single_model(
                qual_candidate,
                qual_classes_path,
                qual_test_dir,
                os.path.join(MODELS_DIR, "food_quality_cm_cand.png"),
                "Candidate Food Quality — Confusion Matrix",
            )
            qual_acc_after = qual_eval_cand.get("accuracy", 0.0)
            if qual_acc_after >= qual_acc_before - 0.5:
                shutil.move(qual_candidate, qual_model_path)
                snap = save_version_snapshot(qual_model_path, "quality", f"v_{tag}")
                cand_cm = os.path.join(MODELS_DIR, "food_quality_cm_cand.png")
                if os.path.exists(cand_cm):
                    shutil.move(cand_cm, os.path.join(MODELS_DIR, "food_quality_cm.png"))
                eval_report["food_quality"] = qual_eval_cand
                db.record_model_version(
                    model_type="quality",
                    version_tag=f"v_{tag}",
                    model_path=qual_model_path,
                    backup_path=snap,
                    val_accuracy=val_acc,
                    accuracy=qual_acc_after,
                    f1_score=qual_eval_cand.get("f1_weighted"),
                    samples_trained=len(qual_paths),
                    dataset_version=f"base+{qual_fb_count}fb",
                    supported_classes=qual_classes,
                    notes=f"Fine-tuned with {qual_fb_count} verified sample(s); test acc {qual_acc_before}% -> {qual_acc_after}%",
                )
                promoted_any = True
                notes.append(f"Quality promoted ({qual_acc_before}% -> {qual_acc_after}%)")
            else:
                if os.path.exists(qual_candidate):
                    os.remove(qual_candidate)
                notes.append(f"Quality rejected ({qual_acc_before}% -> {qual_acc_after}%)")

        if promoted_any:
            with open(eval_report_path, "w", encoding="utf-8") as f:
                json.dump(eval_report, f, indent=2)
            for row in approved:
                db.update_feedback_status(
                    row["id"],
                    "Trained",
                    admin_response="Verified, included in retraining, and model promoted.",
                    reviewer="system",
                )
            if on_promoted_callback:
                on_promoted_callback()

        status_str = "completed" if promoted_any else "rejected"
        msg = "; ".join(notes) if notes else "No eligible samples matched trained classes."
        db.finish_training_run(
            run_id,
            status=status_str,
            rec_acc_before=rec_acc_before,
            rec_acc_after=rec_acc_after,
            qual_acc_before=qual_acc_before,
            qual_acc_after=qual_acc_after,
            promoted=promoted_any,
            message=msg,
        )
        return {
            "started": True,
            "run_id": run_id,
            "status": status_str,
            "promoted": promoted_any,
            "rec_acc_before": rec_acc_before,
            "rec_acc_after": rec_acc_after,
            "qual_acc_before": qual_acc_before,
            "qual_acc_after": qual_acc_after,
            "message": msg,
        }
    except Exception as e:
        if run_id is not None:
            db.finish_training_run(run_id, status="failed", promoted=False, message=str(e))
        return {"started": True, "status": "failed", "promoted": False, "message": str(e)}
    finally:
        _training_lock.release()


def rollback_model(version_id: int, on_rollback_callback=None) -> dict:
    versions = db.list_model_versions()
    target = next((v for v in versions if v["id"] == version_id), None)
    if not target:
        return {"success": False, "message": f"Model version {version_id} not found."}

    snapshot_path = target.get("backup_path")
    if not snapshot_path or not os.path.exists(snapshot_path):
        return {"success": False, "message": "Snapshot file for this version is missing."}

    dest_path = target["model_path"]
    shutil.copy2(snapshot_path, dest_path)

    conn = db.get_connection()
    try:
        conn.execute(
            "UPDATE model_versions SET is_active = 0 WHERE model_type = ?",
            (target["model_type"],),
        )
        conn.execute("UPDATE model_versions SET is_active = 1 WHERE id = ?", (version_id,))
        conn.commit()
    finally:
        conn.close()

    if on_rollback_callback:
        on_rollback_callback()

    return {
        "success": True,
        "message": f"Rolled back {target['model_type']} model to {target['version_tag']}.",
    }
