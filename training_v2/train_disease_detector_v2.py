"""
Production-Ready Retinal Disease Detector Training Script
4-Class Classification: AMD, Diabetic_Retinopathy, Glaucoma, Normal

Features:
- Class imbalance handling via class weights
- Strong regularization to prevent overfitting
- Advanced data augmentation
- Two-phase training (freeze → fine-tune)
- Comprehensive callbacks and logging
- Reproducible results
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TF warnings

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB3
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, 
    CSVLogger, TensorBoard
)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
from datetime import datetime
import json
from pathlib import Path

from config import cfg

# ================= REPRODUCIBILITY =================
np.random.seed(cfg.RANDOM_SEED)
tf.random.set_seed(cfg.RANDOM_SEED)

# ================= FOCAL LOSS FOR CLASS IMBALANCE =================
class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor in range (0,1) to balance positive/negative examples
        gamma: Exponent of the modulating factor (1 - p_t)^gamma (default: 2.0)
    
    Reference: https://arxiv.org/abs/1708.02002
    """
    def __init__(self, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
    
    def call(self, y_true, y_pred):
        # Clip predictions to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        
        # Calculate cross entropy
        cross_entropy = -y_true * tf.math.log(y_pred)
        
        # Calculate focal loss
        focal_weight = self.alpha * tf.pow(1.0 - y_pred, self.gamma)
        focal_loss = focal_weight * cross_entropy
        
        return tf.reduce_sum(focal_loss, axis=-1)

# ================= LOGGING SETUP =================
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
log_file = cfg.LOGS_DIR / f"training_{timestamp}.log"

def log_print(message):
    """Print and log to file"""
    try:
        print(message)
    except UnicodeEncodeError:
        # Fallback for terminals that don't support special characters
        print(message.encode('ascii', 'ignore').decode('ascii'))
        
    with open(log_file, 'a', encoding='utf-8') as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} - {message}\n")

log_print("=" * 80)
log_print("RETINAL DISEASE DETECTOR - PRODUCTION TRAINING")
log_print("=" * 80)
log_print(f"Configuration: {cfg.BASE_MODEL}, Image Size: {cfg.IMG_SIZE}x{cfg.IMG_SIZE}")
log_print(f"Loss Function: Focal Loss (alpha={cfg.FOCAL_LOSS_ALPHA}, gamma={cfg.FOCAL_LOSS_GAMMA}) for class imbalance")
log_print(f"Anti-Overfitting: Dropout={cfg.DROPOUT_RATE}, L2={cfg.L2_REGULARIZATION}")
log_print(f"Early Stopping Patience: {cfg.EARLY_STOPPING_PATIENCE} epochs")

# ================= DATA GENERATORS =================
log_print("\n[1/6] Setting up data generators...")

train_datagen = ImageDataGenerator(
    # rescale=1./255, # REMOVED: EfficientNetB3 handles rescaling internally
    validation_split=cfg.VALIDATION_SPLIT,
    **cfg.AUGMENTATION_CONFIG
)

val_datagen = ImageDataGenerator(
    # rescale=1./255, # REMOVED
    validation_split=cfg.VALIDATION_SPLIT
)

train_gen = train_datagen.flow_from_directory(
    directory=cfg.DATASET_DIR,
    target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
    batch_size=cfg.BATCH_SIZE,
    class_mode="categorical",
    subset="training",
    shuffle=True,
    seed=cfg.RANDOM_SEED
)

val_gen = val_datagen.flow_from_directory(
    directory=cfg.DATASET_DIR,
    target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
    batch_size=cfg.BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=cfg.RANDOM_SEED
)

log_print(f"Training samples: {train_gen.samples}")
log_print(f"Validation samples: {val_gen.samples}")
log_print(f"Class mapping: {train_gen.class_indices}")

# ================= CLASS WEIGHTS (Handle Imbalance) =================
log_print("\n[2/6] Computing class weights for imbalanced dataset...")

# Get class distribution
class_counts = {}
for class_name, class_idx in train_gen.class_indices.items():
    class_counts[class_idx] = len(os.listdir(cfg.DATASET_DIR / class_name))

log_print("Class distribution:")
for class_name, class_idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
    log_print(f"  {class_name}: {class_counts[class_idx]} images")

# Compute class weights (inverse frequency)
class_labels = np.array([class_counts[i] for i in range(cfg.NUM_CLASSES)])
class_weights_array = compute_class_weight(
    class_weight='balanced',
    classes=np.arange(cfg.NUM_CLASSES),
    y=np.repeat(np.arange(cfg.NUM_CLASSES), class_labels)
)
class_weights = {i: weight for i, weight in enumerate(class_weights_array)}

# MANUAL OVERRIDE: Boost Glaucoma weight to prioritize recall
# Balanced weight was ~0.98. AMD is ~2.2. Boosting Glaucoma to 1.5.
glaucoma_idx = train_gen.class_indices['Glaucoma']
class_weights[glaucoma_idx] = 1.5

log_print("Computed class weights (higher = more penalty for errors):")
for class_name, class_idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
    log_print(f"  {class_name}: {class_weights[class_idx]:.3f}")

# ================= MODEL ARCHITECTURE =================
log_print(f"\n[3/6] Building model with {cfg.BASE_MODEL}...")

base_model = EfficientNetB3(
    include_top=False,
    weights="imagenet",
    input_shape=(cfg.IMG_SIZE, cfg.IMG_SIZE, 3)
)

# Freeze base model initially
base_model.trainable = False

# Build classification head with strong regularization
model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.BatchNormalization(),
    
    # First dense layer with L2 regularization
    layers.Dense(
        512, 
        kernel_regularizer=regularizers.l2(cfg.L2_REGULARIZATION)
    ),
    layers.LeakyReLU(alpha=0.1), # Better than ReLU for avoiding dead neurons
    layers.Dropout(cfg.DROPOUT_RATE),
    layers.BatchNormalization(),
    
    # Second dense layer
    layers.Dense(
        256, 
        kernel_regularizer=regularizers.l2(cfg.L2_REGULARIZATION)
    ),
    layers.LeakyReLU(alpha=0.1),
    layers.Dropout(cfg.DROPOUT_RATE),
    
    # Output layer
    layers.Dense(cfg.NUM_CLASSES, activation="softmax")
], name="RetinalDiseaseDetector")

# Compile model with Focal Loss
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE_PHASE1),
    loss=FocalLoss(alpha=cfg.FOCAL_LOSS_ALPHA, gamma=cfg.FOCAL_LOSS_GAMMA),
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc", curve='ROC'),  # Fixed: removed multi_label
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)

log_print(f"Model built successfully!")
log_print(f"Total parameters: {model.count_params():,}")
log_print(f"Trainable parameters: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

# ================= CALLBACKS =================
log_print("\n[4/6] Setting up callbacks...")

callbacks_phase1 = [
    ModelCheckpoint(
        filepath=str(cfg.MODEL_DIR / cfg.MODEL_NAME),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
        save_weights_only=False
    ),
    EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=cfg.EARLY_STOPPING_PATIENCE,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_accuracy",
        mode="max",
        factor=cfg.LR_REDUCE_FACTOR,
        patience=cfg.LR_REDUCE_PATIENCE,
        min_lr=cfg.MIN_LR,
        verbose=1
    ),
    CSVLogger(
        filename=str(cfg.LOGS_DIR / f"training_phase1_{timestamp}.csv"),
        separator=',',
        append=False
    ),
    TensorBoard(
        log_dir=str(cfg.LOGS_DIR / f"tensorboard_{timestamp}"),
        histogram_freq=0,
        write_graph=False
    )
]

log_print(f"Callbacks configured:")
log_print(f"  - ModelCheckpoint (monitor: val_auc)")
log_print(f"  - EarlyStopping (patience: {cfg.EARLY_STOPPING_PATIENCE})")
log_print(f"  - ReduceLROnPlateau (patience: {cfg.LR_REDUCE_PATIENCE})")
log_print(f"  - CSVLogger, TensorBoard")

# ================= PHASE 1: TRAIN WITH FROZEN BASE =================
log_print("\n" + "=" * 80)
log_print("PHASE 1: TRAINING WITH FROZEN BASE MODEL")
log_print("=" * 80)

epochs_phase1 = cfg.EPOCHS_PHASE1
steps_per_epoch = None
validation_steps = None

if cfg.TEST_MODE:
    log_print("\n[!] TEST MODE ENABLED - Using reduced epochs and steps")
    epochs_phase1 = 2
    steps_per_epoch = cfg.TEST_STEPS_PER_EPOCH
    validation_steps = cfg.TEST_VALIDATION_STEPS

history_phase1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs_phase1,
    callbacks=callbacks_phase1,
    class_weight=class_weights,  # Apply class weights
    verbose=cfg.VERBOSE,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps
)

log_print("\n[+] Phase 1 training complete!")
log_print(f"Best validation AUC: {max(history_phase1.history['val_auc']):.4f}")
log_print(f"Best validation accuracy: {max(history_phase1.history['val_accuracy']):.4f}")

# ================= PHASE 2: FINE-TUNING =================
log_print("\n" + "=" * 80)
log_print("PHASE 2: FINE-TUNING LAST LAYERS")
log_print("=" * 80)

# Unfreeze last 125 layers of EfficientNetB3
log_print(f"Unfreezing last 125 layers of {cfg.BASE_MODEL}...")
for layer in base_model.layers[-125:]:
    # Keep BatchNormalization layers frozen (check by class name for robustness)
    if 'BatchNormalization' not in layer.__class__.__name__:
        if hasattr(layer, 'trainable'):  # Safety check
            layer.trainable = True

log_print(f"Trainable parameters after unfreezing: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

# Recompile with lower learning rate and Focal Loss
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=cfg.LEARNING_RATE_PHASE2),
    loss=FocalLoss(alpha=cfg.FOCAL_LOSS_ALPHA, gamma=cfg.FOCAL_LOSS_GAMMA),
    metrics=[
        "accuracy",
        keras.metrics.AUC(name="auc", curve='ROC'),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)

# Phase 2 callbacks
callbacks_phase2 = [
    ModelCheckpoint(
        filepath=str(cfg.MODEL_DIR / cfg.FINETUNED_MODEL_NAME),
        monitor="val_accuracy",
        mode="max",
        save_best_only=True,
        verbose=1,
        save_weights_only=False
    ),
    EarlyStopping(
        monitor="val_accuracy",
        mode="max",
        patience=8,  # Slightly less patience for fine-tuning
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor="val_accuracy",
        mode="max",
        factor=0.5,
        patience=4,
        min_lr=cfg.MIN_LR,
        verbose=1
    ),
    CSVLogger(
        filename=str(cfg.LOGS_DIR / f"training_phase2_{timestamp}.csv"),
        separator=',',
        append=False
    )
]

epochs_phase2 = cfg.EPOCHS_PHASE2
if cfg.TEST_MODE:
    epochs_phase2 = 2

history_phase2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=epochs_phase2,
    callbacks=callbacks_phase2,
    class_weight=class_weights,
    verbose=cfg.VERBOSE,
    steps_per_epoch=steps_per_epoch,
    validation_steps=validation_steps
)

log_print("\n[+] Phase 2 fine-tuning complete!")
log_print(f"Best validation AUC: {max(history_phase2.history['val_auc']):.4f}")
log_print(f"Best validation accuracy: {max(history_phase2.history['val_accuracy']):.4f}")

# ================= SAVE TRAINING HISTORY =================
log_print("\n[5/6] Saving training history...")

history_data = {
    'phase1': {k: [float(v) for v in vals] for k, vals in history_phase1.history.items()},
    'phase2': {k: [float(v) for v in vals] for k, vals in history_phase2.history.items()},
    'config': {
        'model': cfg.BASE_MODEL,
        'img_size': cfg.IMG_SIZE,
        'batch_size': cfg.BATCH_SIZE,
        'dropout': cfg.DROPOUT_RATE,
        'l2_reg': cfg.L2_REGULARIZATION,
        'class_weights': {k: float(v) for k, v in class_weights.items()}
    }
}

history_file = cfg.LOGS_DIR / f"history_{timestamp}.json"
with open(history_file, 'w') as f:
    json.dump(history_data, f, indent=2)

log_print(f"Training history saved to: {history_file}")

# ================= PLOT TRAINING HISTORY =================
log_print("\n[6/6] Generating training plots...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Training History - Retinal Disease Detector', fontsize=16, fontweight='bold')

# Combine histories
all_train_acc = history_phase1.history['accuracy'] + history_phase2.history['accuracy']
all_val_acc = history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy']
all_train_loss = history_phase1.history['loss'] + history_phase2.history['loss']
all_val_loss = history_phase1.history['val_loss'] + history_phase2.history['val_loss']
all_train_auc = history_phase1.history['auc'] + history_phase2.history['auc']
all_val_auc = history_phase1.history['val_auc'] + history_phase2.history['val_auc']

epochs_total = len(all_train_acc)
phase1_end = len(history_phase1.history['accuracy'])

# Accuracy
axes[0, 0].plot(range(1, epochs_total + 1), all_train_acc, 'b-', label='Training', linewidth=2)
axes[0, 0].plot(range(1, epochs_total + 1), all_val_acc, 'r-', label='Validation', linewidth=2)
axes[0, 0].axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning starts')
axes[0, 0].set_title('Model Accuracy', fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Accuracy')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Loss
axes[0, 1].plot(range(1, epochs_total + 1), all_train_loss, 'b-', label='Training', linewidth=2)
axes[0, 1].plot(range(1, epochs_total + 1), all_val_loss, 'r-', label='Validation', linewidth=2)
axes[0, 1].axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning starts')
axes[0, 1].set_title('Model Loss', fontweight='bold')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Loss')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# AUC
axes[1, 0].plot(range(1, epochs_total + 1), all_train_auc, 'b-', label='Training', linewidth=2)
axes[1, 0].plot(range(1, epochs_total + 1), all_val_auc, 'r-', label='Validation', linewidth=2)
axes[1, 0].axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7, label='Fine-tuning starts')
axes[1, 0].set_title('Model AUC', fontweight='bold')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('AUC')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Overfitting indicator (gap between train and val accuracy)
gap = [t - v for t, v in zip(all_train_acc, all_val_acc)]
axes[1, 1].plot(range(1, epochs_total + 1), gap, 'purple', linewidth=2)
axes[1, 1].axhline(y=0, color='green', linestyle='--', alpha=0.7, label='No overfitting')
axes[1, 1].axvline(x=phase1_end, color='gray', linestyle='--', alpha=0.7)
axes[1, 1].set_title('Overfitting Indicator (Train Acc - Val Acc)', fontweight='bold')
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Accuracy Gap')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].fill_between(range(1, epochs_total + 1), 0, gap, alpha=0.3, color='purple')

plt.tight_layout()
plot_file = cfg.LOGS_DIR / f"training_history_{timestamp}.png"
plt.savefig(plot_file, dpi=150, bbox_inches='tight')
log_print(f"Training plots saved to: {plot_file}")

# ================= FINAL SUMMARY =================
log_print("\n" + "=" * 80)
log_print("TRAINING COMPLETE!")
log_print("=" * 80)
log_print(f"\n📊 Final Results:")
log_print(f"  Phase 1 Best Val Accuracy: {max(history_phase1.history['val_accuracy']):.4f}")
log_print(f"  Phase 1 Best Val AUC: {max(history_phase1.history['val_auc']):.4f}")
log_print(f"  Phase 2 Best Val Accuracy: {max(history_phase2.history['val_accuracy']):.4f}")
log_print(f"  Phase 2 Best Val AUC: {max(history_phase2.history['val_auc']):.4f}")

log_print(f"\n💾 Saved Models:")
log_print(f"  Phase 1: {cfg.MODEL_DIR / cfg.MODEL_NAME}")
log_print(f"  Phase 2: {cfg.MODEL_DIR / cfg.FINETUNED_MODEL_NAME}")

log_print(f"\n📁 Logs & Plots:")
log_print(f"  Training log: {log_file}")
log_print(f"  History JSON: {history_file}")
log_print(f"  Training plot: {plot_file}")

log_print("\n🎯 Next Steps:")
log_print("  1. Run evaluation: python evaluate_model.py")
log_print("  2. Check training plots for overfitting")
log_print("  3. Review per-class metrics")

log_print("\n" + "=" * 80)
# Final save in stable Keras 3 format
model.save(cfg.MODEL_DIR / "disease_detector_best.keras")
log_print(f"Final model also saved in stable format: {cfg.MODEL_DIR / 'disease_detector_best.keras'}")
