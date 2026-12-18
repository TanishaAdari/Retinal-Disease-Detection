import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow import keras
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

def finetune_fast_balance():
    print("="*50)
    print("STARTING FAST BALANCED FINETUNING (ALL CLASSES EQUAL)")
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
    
    # 2. AUTOMATED Balanced Weights
    # This ensures "equal focus" mathematically by penalizing majority classes and boosting minority ones exactly enough to be fair.
    # No manual biases.
    print("[*] Computing balanced weights...")
    class_indices = train_gen.class_indices
    # Get counts from directory to be precise
    class_counts = []
    for cls in cfg.CLASS_NAMES:
        count = len(os.listdir(cfg.DATASET_DIR / cls))
        class_counts.append(count)
    
    total_samples = sum(class_counts)
    num_classes = len(class_counts)
    class_weights_arr = [total_samples / (num_classes * count) for count in class_counts]
    class_weights = dict(enumerate(class_weights_arr))
    
    print(f"Class Counts: {dict(zip(cfg.CLASS_NAMES, class_counts))}")
    print(f"Balanced Weights: {class_weights}")
    
    # 3. Load Model (CONTINUE from current best)
    # We are in training_v2 directory context
    model_path = Path("models/disease_detector_best.keras")
    print(f"[*] Loading model: {model_path}...")
    try:
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
    except Exception as e:
        print(f"[!] Load failed: {e}")
        return

    # 4. Compile
    # Increase LR slightly to 1e-4 for speed (since we are blocked on AMD/DR, we need to move weights)
    print(f"[*] Compiling with Gamma={cfg.FOCAL_LOSS_GAMMA}, LR=1e-4 (Fast Converge)...")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-4), 
        loss=FocalLoss(alpha=cfg.FOCAL_LOSS_ALPHA, gamma=cfg.FOCAL_LOSS_GAMMA),
        metrics=["accuracy", keras.metrics.Recall(name="recall")]
    )
    
    # 5. Train
    print("[*] Starting fast training (12 epochs)...")
    callbacks = [
        ModelCheckpoint("models/disease_detector_fast.keras", save_best_only=True, monitor="val_accuracy", mode="max", verbose=1),
        EarlyStopping(patience=5, monitor="val_accuracy", mode="max", restore_best_weights=True),
        CSVLogger("logs/fast_balance_log.csv")
    ]
    
    history = model.fit(
        train_gen,
        epochs=12,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    print("[+] Fast balancing complete. Saving as best model...")
    model.save("models/disease_detector_best.keras")

if __name__ == "__main__":
    finetune_fast_balance()
