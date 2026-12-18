import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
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

def finetune_final_balance():
    print("="*50)
    print("STARTING FINAL BALANCED FINETUNING (ALL CLASSES)")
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
    
    # 2. FINAL BALANCED WEIGHTS (Optimized for ALL Classes + Speed)
    # Goal: Restore AMD, Maintain DR, Improve Normal/Accuracy
    # 0: AMD, 1: DR, 2: Glaucoma, 3: Normal
    class_weights = {
        0: 3.5,  # AMD: High Boost (Must wake up)
        1: 1.2,  # DR: Moderate (Keep good performance)
        2: 1.0,  # Glaucoma: Standard
        3: 1.0   # Normal: Standard (Increased from 0.8 to improve general accuracy)
    }
    print(f"Final Weights: {class_weights}")
    
    # 3. Load Model
    model_path = Path("models/disease_detector_best.keras")
    print(f"[*] Loading model: {model_path}...")
    try:
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
    except Exception as e:
        print(f"[!] Load failed: {e}")
        return

    # 4. Compile (Increased LR slightly for speed)
    print(f"[*] Compiling with Gamma={cfg.FOCAL_LOSS_GAMMA}, LR=3e-5 (Optimized)...")
    model.compile(
        optimizer=keras.optimizers.Adam(3e-5), 
        loss=FocalLoss(alpha=cfg.FOCAL_LOSS_ALPHA, gamma=cfg.FOCAL_LOSS_GAMMA),
        metrics=["accuracy", keras.metrics.Recall(name="recall")]
    )
    
    # 5. Train (12 Epochs - Fast but effective)
    print("[*] Starting final balanced training (12 epochs)...")
    callbacks = [
        ModelCheckpoint("models/disease_detector_final.keras", save_best_only=True, monitor="val_recall", mode="max", verbose=1),
        EarlyStopping(patience=6, monitor="val_recall", mode="max", restore_best_weights=True),
        CSVLogger("logs/final_balance_log.csv")
    ]
    
    history = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    print("[+] Final balancing complete. Saving as best model...")
    model.save("models/disease_detector_best.keras")

if __name__ == "__main__":
    finetune_final_balance()
