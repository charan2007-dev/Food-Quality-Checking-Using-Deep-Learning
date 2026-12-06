import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support

"""
=============================================================================
AI-Based Food Quality Inspection Using Deep Learning
Model Evaluation Script (evaluate.py)
=============================================================================
Evaluates the saved TensorFlow CNN model against the held-out TEST dataset.
Calculates Accuracy, Precision, Recall, F1-Score, and generates a Confusion Matrix.
If the model file is missing, displays:
"Model not yet trained — evaluation unavailable."
=============================================================================
"""

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
CLASSES = ['Fresh', 'Spoiled', 'Damaged', 'Defective']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_DIR = os.path.join(BASE_DIR, 'dataset', 'test')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'food_quality_cnn.keras')
CLASS_INDICES_PATH = os.path.join(BASE_DIR, 'models', 'class_indices.json')
CONFUSION_MATRIX_PATH = os.path.join(BASE_DIR, 'models', 'confusion_matrix.png')

def plot_confusion_matrix(cm, class_names, save_path):
    """Generates and saves a readable heatmap plot of the Confusion Matrix."""
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Food Quality CNN — Confusion Matrix', fontsize=14, fontweight='bold', pad=15)
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, fontsize=11)
    plt.yticks(tick_marks, class_names, fontsize=11)

    # Add text annotations inside heatmap matrix cells
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=12, fontweight='bold')

    plt.ylabel('True Class', fontsize=12, labelpad=10)
    plt.xlabel('Predicted Class', fontsize=12, labelpad=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Confusion Matrix visualization saved to '{save_path}'")

def evaluate_model():
    print("=================================================================")
    print("      AI-Based Food Quality Inspection — Model Evaluation        ")
    print("=================================================================")

    # Requirement 9: Check if trained model file exists
    if not os.path.exists(MODEL_PATH):
        print("\n" + "="*60)
        print("   [NOTICE] Model not yet trained — evaluation unavailable.")
        print("   Please run 'python train.py' first to build and save the model.")
        print("="*60 + "\n")
        return

    # Check test dataset existence
    if not os.path.exists(TEST_DIR) or len(os.listdir(TEST_DIR)) == 0:
        print(f"[WARNING] Test dataset not found at '{TEST_DIR}'. Invoking sample dataset generator...")
        from create_sample_dataset import build_sample_dataset
        build_sample_dataset()

    # Load class mapping
    class_names = CLASSES
    if os.path.exists(CLASS_INDICES_PATH):
        try:
            with open(CLASS_INDICES_PATH, 'r') as f:
                indices_map = json.load(f)
                sorted_classes = sorted(indices_map.items(), key=lambda x: int(x[1]))
                class_names = [item[0] for item in sorted_classes]
        except Exception:
            pass

    # Load Model
    print(f"\n[1/3] Loading trained CNN model from '{MODEL_PATH}'...")
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        return

    # Prepare Test Data Generator (Strictly Rescaling Pixel Intensities)
    print(f"[2/3] Processing test dataset images from '{TEST_DIR}'...")
    test_datagen = ImageDataGenerator(rescale=1.0/255.0)
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=class_names,
        shuffle=False # Crucial for matching ground truth labels with predictions
    )

    if test_generator.samples == 0:
        print("[ERROR] No test images found in test directory.")
        return

    # Generate Predictions
    print("[3/3] Running inference on held-out TEST dataset...")
    predictions = model.predict(test_generator, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = test_generator.classes

    # Compute Core Evaluation Metrics
    acc = accuracy_score(true_classes, predicted_classes)
    precision, recall, f1, _ = precision_recall_fscore_support(true_classes, predicted_classes, average='weighted')
    cm = confusion_matrix(true_classes, predicted_classes)

    print("\n" + "="*60)
    print("                 OFFICIAL EVALUATION REPORT                  ")
    print("="*60)
    print(f" Test Dataset Samples : {test_generator.samples}")
    print(f" Overall Accuracy     : {acc * 100:.2f}%")
    print(f" Weighted Precision   : {precision * 100:.2f}%")
    print(f" Weighted Recall      : {recall * 100:.2f}%")
    print(f" Weighted F1-Score    : {f1 * 100:.2f}%")
    print("="*60)

    print("\nDetailed Per-Class Classification Report:")
    print(classification_report(true_classes, predicted_classes, target_names=class_names, digits=4))

    print("Confusion Matrix:")
    print(cm)
    print("="*60 + "\n")

    # Plot & Save Confusion Matrix
    plot_confusion_matrix(cm, class_names, CONFUSION_MATRIX_PATH)

if __name__ == '__main__':
    evaluate_model()
