"""
Dual-Model Evaluation Script (evaluate_models.py)
-------------------------------------------------
Evaluates both Food Identification (Model 1) and Food Quality (Model 2)
independently on held-out test datasets.

Generates:
- Accuracy, Weighted Precision, Recall, F1-Score
- Per-class Classification Report
- Confusion Matrix PNG plots
- Structured JSON evaluation report (models/evaluation_report.json)
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from train_food_recognition import make_tf_dataset, scan_hierarchical_split

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32


def plot_confusion_matrix(cm, class_names, save_path, title):
    fig_w = max(7, len(class_names) * 0.85)
    fig_h = max(6, len(class_names) * 0.75)
    plt.figure(figsize=(fig_w, fig_h))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title, fontsize=13, fontweight="bold", pad=12)
    plt.colorbar()

    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=45, ha="right", fontsize=10)
    plt.yticks(ticks, class_names, fontsize=10)

    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
                fontweight="bold",
            )

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def evaluate_single_model(model_path: str, classes_path: str, test_dir: str, cm_path: str, title: str):
    if not os.path.exists(model_path):
        return {"status": "missing_model", "model_path": model_path}
    if not os.path.isdir(test_dir):
        return {"status": "missing_test_dir", "test_dir": test_dir}

    with open(classes_path, "r", encoding="utf-8") as f:
        class_map = json.load(f)
    class_names = [k for k, _ in sorted(class_map.items(), key=lambda x: int(x[1]))]

    model = tf.keras.models.load_model(model_path)
    paths, labels, _ = scan_hierarchical_split(test_dir, class_names=class_names)
    test_ds = make_tf_dataset(paths, labels, len(class_names), BATCH_SIZE, shuffle=False)

    y_true = np.array(labels)
    probs = model.predict(test_ds, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )

    misclassified = []
    for idx, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if yt != yp:
            misclassified.append({
                "file": os.path.basename(paths[idx]),
                "true_label": class_names[int(yt)],
                "predicted_label": class_names[int(yp)],
                "confidence": round(float(probs[idx][int(yp)]) * 100.0, 2),
            })

    plot_confusion_matrix(cm, class_names, cm_path, title)

    return {
        "status": "ok",
        "samples": int(len(y_true)),
        "classes": class_names,
        "accuracy": round(acc * 100, 2),
        "precision_weighted": round(float(prec) * 100, 2),
        "recall_weighted": round(float(rec) * 100, 2),
        "f1_weighted": round(float(f1) * 100, 2),
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_path": cm_path,
        "per_class_report": report_dict,
        "misclassified_count": len(misclassified),
        "misclassified_examples": misclassified[:25],
    }


def evaluate_all(models_dir: str = "models"):
    rec_res = evaluate_single_model(
        model_path=os.path.join(models_dir, "food_recognition_model.keras"),
        classes_path=os.path.join(models_dir, "food_recognition_classes.json"),
        test_dir=os.path.join("dataset", "test"),
        cm_path=os.path.join(models_dir, "food_recognition_cm.png"),
        title="Food Identification (23 Classes) — Confusion Matrix",
    )
    qual_res = evaluate_single_model(
        model_path=os.path.join(models_dir, "food_quality_model.keras"),
        classes_path=os.path.join(models_dir, "food_quality_classes.json"),
        test_dir=os.path.join("dataset_quality", "test"),
        cm_path=os.path.join(models_dir, "food_quality_cm.png"),
        title="Food Quality — Confusion Matrix",
    )

    summary = {
        "food_recognition": rec_res,
        "food_quality": qual_res,
    }
    out_path = os.path.join(models_dir, "evaluation_report.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps({
        "food_recognition": {k: v for k, v in rec_res.items() if k not in ("per_class_report", "confusion_matrix")},
        "food_quality": {k: v for k, v in qual_res.items() if k not in ("per_class_report", "confusion_matrix")},
    }, indent=2))
    return summary


if __name__ == "__main__":
    evaluate_all()
