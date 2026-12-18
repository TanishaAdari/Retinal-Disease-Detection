import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger
from sklearn.utils.class_weight import compute_class_weight
from pathlib import Path
from config import cfg

# --- Custom Loss ---
class FocalLoss(keras.losses.Loss):
    def __init__(self, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        focal_weight = self.alpha * tf.pow(1.0 - y_pred, self.gamma)
        return tf.reduce_sum(focal_weight * cross_entropy, axis=-1)
    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "gamma": self.gamma})
        return config

def finetune_balance():
    print("="*50)
    print("STARTING CLASS BALANCING FINETUNING (AMD/DR FOCUS)")
    print("="*50)
    
    # 1. Data Generators
    train_datagen = ImageDataGenerator(validation_split=cfg.VALIDATION_SPLIT, **cfg.AUGMENTATION_CONFIG)
    val_datagen = ImageDataGenerator(validation_split=cfg.VALIDATION_SPLIT)
    
    train_gen = train_datagen.flow_from_directory(
        cfg.DATASET_DIR, target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=cfg.BATCH_SIZE, class_mode="categorical", subset="training", seed=42
    )
    val_gen = val_datagen.flow_from_directory(
        cfg.DATASET_DIR, target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=cfg.BATCH_SIZE, class_mode="categorical", subset="validation", shuffle=False, seed=42
    )
    
    # 2. TARGETED Class Weights
    # 0: AMD, 1: DR, 2: Glaucoma, 3: Normal
    # We heavily boost AMD and DR because they are currently 0.0 recall.
    # Normal is suppressed slightly.
    class_weights = {
        0: 3.0,  # AMD (Boost heavily)
        1: 2.0,  # DR (Boost)
        2: 1.2,  # Glaucoma (Keep existing momentum)
        3: 0.7   # Normal (Suppress to force looking for diseases)
    }
    print(f"Targeted Weights: {class_weights}")
    
    # 3. Load Model (CONTINUE from current best, DO NOT RESET)
    model_path = Path("models/disease_detector_best.keras")
    print(f"[*] Loading model for balancing: {model_path}...")
    try:
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
    except Exception as e:
        print(f"[!] Load failed: {e}")
        return

    # 4. Compile
    # Keep the same trainable configuration (Top 50 layers unfreezed)
    print(f"[*] Compiling with Gamma={cfg.FOCAL_LOSS_GAMMA}, LR=5e-5 (Low for stability)...")
    model.compile(
        optimizer=keras.optimizers.Adam(5e-5), # Lower LR to not break what we learned
        loss=FocalLoss(alpha=cfg.FOCAL_LOSS_ALPHA, gamma=cfg.FOCAL_LOSS_GAMMA),
        metrics=["accuracy", keras.metrics.Recall(name="recall")]
    )
    
    # 5. Train
    print("[*] Starting balancing training (15 epochs)...")
    callbacks = [
        ModelCheckpoint("models/disease_detector_balanced.keras", save_best_only=True, monitor="val_recall", mode="max", verbose=1),
        EarlyStopping(patience=5, monitor="val_recall", mode="max", restore_best_weights=True),
        CSVLogger("logs/balancing_log.csv")
    ]
    
    history = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    print("[+] Balancing complete. Saving as best model...")
    model.save("models/disease_detector_best.keras")

if __name__ == "__main__":
    finetune_balance()
