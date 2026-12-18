"""
Training Script: Retinal vs Non-Retinal Image Classifier
Binary classifier:
0 → Non-retinal
1 → Retinal
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
import json
import matplotlib.pyplot as plt
from datetime import datetime
import numpy as np

# ================= CONFIG =================
BASE_DIR = Path(__file__).parent
DATASET_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
LOGS_DIR = BASE_DIR / "logs"
LOGS_DIR.mkdir(exist_ok=True)

NON_RETINAL_DIR = DATASET_DIR / "non_retinal"
RETINAL_DIR = DATASET_DIR / "retinal" / "ODIR-5K" / "ODIR-5K"

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 2  # Reduced for quick graph generation as discussed
LEARNING_RATE = 1e-4
# =========================================

print("=" * 60)
print("RETINAL vs NON-RETINAL CLASSIFIER TRAINING")
print("=" * 60)

# ================= LOAD NON-RETINAL =================
non_retinal_df = pd.read_csv(NON_RETINAL_DIR / "train.csv")[["Image"]]
non_retinal_df["Image"] = non_retinal_df["Image"].apply(
    lambda x: str(NON_RETINAL_DIR / "train" / x)
)
non_retinal_df["label"] = "non-retinal" # NON-RETINAL

# ================= LOAD RETINAL =================
retinal_images = list((RETINAL_DIR / "Training Images").glob("*.jpg"))
retinal_df = pd.DataFrame({
    "Image": [str(p) for p in retinal_images],
    "label": "retinal" # RETINAL
})

# ================= COMBINE =================
df = pd.concat([non_retinal_df, retinal_df], ignore_index=True)

# ================= TRAIN / VAL SPLIT =================
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

print(f"Training samples: {len(train_df)}")
print(f"Validation samples: {len(val_df)}")

# ================= DATA GENERATORS =================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.1,
    horizontal_flip=True
)


val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_dataframe(
    dataframe=train_df,
    x_col="Image",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=True
)

val_gen = val_datagen.flow_from_dataframe(
    val_df,
    x_col="Image",
    y_col="label",
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# ================= MODEL =================
base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer=keras.optimizers.Adam(LEARNING_RATE),
    loss="binary_crossentropy",
    metrics=[
        "accuracy", 
        keras.metrics.AUC(name="auc"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# ================= CALLBACKS =================
callbacks = [
    ModelCheckpoint(
        filepath=str(MODEL_DIR / "retinal_classifier.h5"),
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=6,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_auc",
        mode="max",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# ================= TRAIN =================
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# Save history and generate plots
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
history_file = LOGS_DIR / f"classifier_history_{timestamp}.json"
history_dict = {str(k): [float(v) for v in vals] for k, vals in history.history.items()}

with open(history_file, 'w') as f:
    json.dump(history_dict, f, indent=2)

print("\nGenerating training plots...")
epochs_range = range(1, len(history_dict.get('accuracy', [])) + 1)
plt.figure(figsize=(15, 10))

# Accuracy
plt.subplot(2, 2, 1)
plt.plot(epochs_range, history_dict.get('accuracy', []), label='Train Acc')
plt.plot(epochs_range, history_dict.get('val_accuracy', []), label='Val Acc')
plt.title('Accuracy')
plt.legend()

# Loss
plt.subplot(2, 2, 2)
plt.plot(epochs_range, history_dict.get('loss', []), label='Train Loss')
plt.plot(epochs_range, history_dict.get('val_loss', []), label='Val Loss')
plt.title('Loss')
plt.legend()

# Precision/Recall
plt.subplot(2, 2, 3)
plt.plot(epochs_range, history_dict.get('precision', []), label='Train Prec')
plt.plot(epochs_range, history_dict.get('val_precision', []), label='Val Prec')
plt.title('Precision')
plt.legend()

plt.subplot(2, 2, 4)
plt.plot(epochs_range, history_dict.get('recall', []), label='Train Rec')
plt.plot(epochs_range, history_dict.get('val_recall', []), label='Val Rec')
plt.title('Recall')
plt.legend()

plt.tight_layout()
plot_file = LOGS_DIR / f"classifier_plots_{timestamp}.png"
plt.savefig(plot_file)
print(f"Plots saved to {plot_file}")

print("\n[DONE] Retinal classifier training complete!")
print(f"Model saved at: {MODEL_DIR / 'retinal_classifier.h5'}")
model.save(MODEL_DIR / "retinal_classifier.keras")
print(f"Model also saved as: {MODEL_DIR / 'retinal_classifier.keras'}")
