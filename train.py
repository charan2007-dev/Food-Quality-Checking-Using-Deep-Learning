import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras import layers, models # type: ignore
from tensorflow.keras.preprocessing.image import ImageDataGenerator # type: ignore

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 15
CLASSES = ['Fresh', 'Spoiled', 'Damaged', 'Defective']

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
TRAIN_DIR = os.path.join(DATASET_DIR, 'train')
VAL_DIR = os.path.join(DATASET_DIR, 'validation')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

MODEL_SAVE_PATH = os.path.join(MODELS_DIR, 'food_quality_cnn.keras')
CLASS_INDICES_PATH = os.path.join(MODELS_DIR, 'class_indices.json')
GRAPH_SAVE_PATH = os.path.join(MODELS_DIR, 'training_history.png')

def ensure_dataset_exists():
    if not os.path.exists(TRAIN_DIR) or len(os.listdir(TRAIN_DIR)) == 0:
        print("[INFO] Dataset not found or empty. Invoking sample dataset generator...")
        from create_sample_dataset import build_sample_dataset
        build_sample_dataset(force_recreate=True)

def build_cnn_model(input_shape=(224, 224, 3), num_classes=4):
    """
    Constructs a MobileNetV2 Deep Transfer Learning Architecture for Food Quality Classification.
    
    Architecture:
    1. Base Model: MobileNetV2 pre-trained on ImageNet (extracts robust high-level visual features).
    2. Global Average Pooling 2D layer.
    3. Dense Layer (256 units, ReLU, L2 Regularization).
    4. Batch Normalization & Dropout (0.4).
    5. Output Softmax Layer (4 quality classes: Fresh, Spoiled, Damaged, Defective).
    """
    try:
        base_model = tf.keras.applications.MobileNetV2(
            input_shape=input_shape,
            include_top=False,
            weights='imagenet'
        )
        base_model.trainable = True
        # Fine-tune upper layers of MobileNetV2 while keeping lower layers stable
        for layer in base_model.layers[:-30]:
            layer.trainable = False
            
        inputs = layers.Input(shape=input_shape)
        x = base_model(inputs)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(256, activation='relu', kernel_regularizer=tf.keras.regularizers.l2(0.001))(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.4)(x)
        outputs = layers.Dense(num_classes, activation='softmax', name='quality_output')(x)
        
        model = models.Model(inputs=inputs, outputs=outputs, name="Food_Quality_MobileNetV2")
        return model
    except Exception as e:
        print(f"[WARNING] MobileNetV2 transfer learning failed: {e}. Falling back to 4-Block CNN.")
        model = models.Sequential([
            layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape, name='conv1'),
            layers.MaxPooling2D((2, 2), name='pool1'),
            layers.Conv2D(64, (3, 3), activation='relu', name='conv2'),
            layers.MaxPooling2D((2, 2), name='pool2'),
            layers.Conv2D(128, (3, 3), activation='relu', name='conv3'),
            layers.MaxPooling2D((2, 2), name='pool3'),
            layers.Conv2D(128, (3, 3), activation='relu', name='conv4'),
            layers.MaxPooling2D((2, 2), name='pool4'),
            layers.Flatten(name='flatten'),
            layers.Dense(128, activation='relu', name='fc_dense'),
            layers.Dropout(0.4, name='dropout_regularization'),
            layers.Dense(num_classes, activation='softmax', name='quality_output')
        ], name="Food_Quality_CNN_Fallback")
        return model

def plot_training_history(history, save_path):
    acc = history.history.get('accuracy', [])
    val_acc = history.history.get('val_accuracy', [])
    loss = history.history.get('loss', [])
    val_loss = history.history.get('val_loss', [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, 'b-o', label='Training Accuracy')
    plt.plot(epochs_range, val_acc, 'g-s', label='Validation Accuracy')
    plt.title('Training & Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right')

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, 'r-o', label='Training Loss')
    plt.plot(epochs_range, val_loss, 'm-s', label='Validation Loss')
    plt.title('Training & Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Categorical Crossentropy)')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='upper right')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[INFO] Saved training progress graphs to '{save_path}'")

def main():
    print("=================================================================")
    print("      AI-Based Food Quality Inspection — Model Training          ")
    print("=================================================================")

    os.makedirs(MODELS_DIR, exist_ok=True)
    ensure_dataset_exists()

    train_datagen = ImageDataGenerator(
        rescale=1.0/255.0,
        rotation_range=15,
        width_shift_range=0.05,
        height_shift_range=0.05,
        horizontal_flip=True
    )

    val_datagen = ImageDataGenerator(rescale=1.0/255.0)

    print(f"\n[1/5] Loading datasets from '{DATASET_DIR}'...")
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASSES,
        shuffle=True
    )

    val_generator = val_datagen.flow_from_directory(
        VAL_DIR,
        target_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASSES,
        shuffle=False
    )

    class_indices = train_generator.class_indices
    with open(CLASS_INDICES_PATH, 'w') as f:
        json.dump(class_indices, f, indent=4)
    print(f"[2/5] Saved class index mapping {class_indices} to '{CLASS_INDICES_PATH}'")

    print("\n[3/5] Compiling Convolutional Neural Network (CNN)...")
    model = build_cnn_model(input_shape=(224, 224, 3), num_classes=len(CLASSES))

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    model.summary()

    print(f"\n[4/5] Training CNN Model for {EPOCHS} epochs...")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=val_generator
    )

    print("\n[5/5] Saving Trained Model and Graphs...")
    model.save(MODEL_SAVE_PATH)
    print(f"[SUCCESS] Trained CNN model successfully saved to '{MODEL_SAVE_PATH}'")

    plot_training_history(history, GRAPH_SAVE_PATH)
    print("\nTraining complete! You can now run evaluate.py or start Flask with app.py.")

if __name__ == '__main__':
    main()
