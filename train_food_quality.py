"""
Model 2 Training Script: Food Quality Classification (train_food_quality.py)
----------------------------------------------------------------------------
Trains a MobileNetV2-based Deep Transfer Learning classifier for visible food
quality inspection (e.g., Fresh vs Rotten), using:
- Consistent MobileNetV2 preprocessing [-1, 1]
- In-graph data augmentation (active only during training)
- Class-balanced loss weighting
- Two-stage training (head warmup + top-layer fine-tuning)
- EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
- Automatic GPU memory growth when GPU is available, CPU fallback otherwise
"""

import os
import json
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.utils.class_weight import compute_class_weight

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
DEFAULT_DATASET_DIR = "dataset_quality"
MODELS_DIR = "models"


def configure_hardware():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        print(f"[INFO] GPU acceleration enabled: {len(gpus)} device(s)")
    else:
        print("[INFO] Running on CPU (no GPU detected)")


def load_datasets(dataset_dir: str, batch_size: int = BATCH_SIZE):
    train_dir = os.path.join(dataset_dir, "train")
    val_dir = os.path.join(dataset_dir, "validation")
    if not os.path.isdir(train_dir) or not os.path.isdir(val_dir):
        raise FileNotFoundError(
            f"Dataset splits missing in '{dataset_dir}'. Run preprocess_dataset.py first."
        )

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
        seed=42,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )

    class_names = list(train_ds.class_names)
    counts = []
    for cls in class_names:
        cls_path = os.path.join(train_dir, cls)
        counts.append(len([f for f in os.listdir(cls_path) if not f.startswith(".")]))
    y_indices = np.concatenate([np.full(c, i) for i, c in enumerate(counts)])
    weights = compute_class_weight("balanced", classes=np.arange(len(class_names)), y=y_indices)
    class_weight = {i: float(w) for i, w in enumerate(weights)}

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    return train_ds, val_ds, class_names, class_weight


def build_quality_model(num_classes: int, input_shape=(224, 224, 3)):
    data_augmentation = models.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.10),
            layers.RandomContrast(0.10),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=input_shape, name="rgb_input")
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="quality_output")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="Food_Quality_MobileNetV2")
    return model, base_model


def plot_history(history_dict: dict, save_path: str, title_prefix: str = "Food Quality"):
    acc = history_dict.get("accuracy", [])
    val_acc = history_dict.get("val_accuracy", [])
    loss = history_dict.get("loss", [])
    val_loss = history_dict.get("val_loss", [])
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, "b-o", label="Train Accuracy")
    plt.plot(epochs, val_acc, "g-s", label="Val Accuracy")
    plt.title(f"{title_prefix} — Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, "r-o", label="Train Loss")
    plt.plot(epochs, val_loss, "m-s", label="Val Loss")
    plt.title(f"{title_prefix} — Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def train_quality(
    dataset_dir: str = DEFAULT_DATASET_DIR,
    models_dir: str = MODELS_DIR,
    epochs_head: int = 4,
    epochs_finetune: int = 6,
    batch_size: int = BATCH_SIZE,
):
    configure_hardware()
    os.makedirs(models_dir, exist_ok=True)

    train_ds, val_ds, class_names, class_weight = load_datasets(dataset_dir, batch_size)
    print(f"[INFO] Food Quality classes ({len(class_names)}): {class_names}")

    class_map = {name: idx for idx, name in enumerate(class_names)}
    class_map_path = os.path.join(models_dir, "food_quality_classes.json")
    with open(class_map_path, "w", encoding="utf-8") as f:
        json.dump(class_map, f, indent=2)

    model, base_model = build_quality_model(num_classes=len(class_names))
    model_path = os.path.join(models_dir, "food_quality_model.keras")

    callbacks_head = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            model_path, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
    ]

    print("\n[Stage 1/2] Training Food Quality classification head...")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    h1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_head,
        class_weight=class_weight,
        callbacks=callbacks_head,
    )

    combined_history = {k: [float(x) for x in v] for k, v in h1.history.items()}

    if epochs_finetune > 0:
        print("\n[Stage 2/2] Fine-tuning upper MobileNetV2 layers...")
        base_model.trainable = True
        for layer in base_model.layers[:-30]:
            layer.trainable = False
        for layer in base_model.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks_ft = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=3, restore_best_weights=True, verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                model_path, monitor="val_accuracy", save_best_only=True, verbose=1
            ),
        ]
        h2 = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_finetune,
            class_weight=class_weight,
            callbacks=callbacks_ft,
        )
        for k, v in h2.history.items():
            combined_history.setdefault(k, []).extend([float(x) for x in v])

    hist_json_path = os.path.join(models_dir, "food_quality_history.json")
    with open(hist_json_path, "w", encoding="utf-8") as f:
        json.dump(combined_history, f, indent=2)

    hist_png_path = os.path.join(models_dir, "food_quality_history.png")
    plot_history(combined_history, hist_png_path, title_prefix="Food Quality")
    print(f"[SUCCESS] Saved Food Quality model to '{model_path}'")
    return model_path, class_map_path, combined_history


def main():
    parser = argparse.ArgumentParser(description="Train Food Quality Model (Model 2).")
    parser.add_argument("--dataset-dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--models-dir", default=MODELS_DIR)
    parser.add_argument("--epochs-head", type=int, default=4)
    parser.add_argument("--epochs-finetune", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    train_quality(
        dataset_dir=args.dataset_dir,
        models_dir=args.models_dir,
        epochs_head=args.epochs_head,
        epochs_finetune=args.epochs_finetune,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
