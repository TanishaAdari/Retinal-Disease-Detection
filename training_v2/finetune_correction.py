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

def reset_weights(layer):
    if hasattr(layer, 'kernel_initializer') and hasattr(layer, 'bias_initializer'):
        print(f"  Resetting {layer.name}")
        layer.kernel.assign(layer.kernel_initializer(tf.shape(layer.kernel)))
        layer.bias.assign(layer.bias_initializer(tf.shape(layer.bias)))

def finetune_correction():
    print("="*50)
    print("STARTING BIAS CORRECTION FINETUNING")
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
    
    # 2. Balanced Class Weights (NO MANUAL OVERRIDE)
    class_counts = np.array([len(os.listdir(cfg.DATASET_DIR / cls)) for cls in cfg.CLASS_NAMES])
    class_weights_arr = compute_class_weight('balanced', classes=np.arange(4), y=np.repeat(np.arange(4), class_counts))
    class_weights = dict(enumerate(class_weights_arr))
    print(f"Balanced Weights: {class_weights}")
    
    # 3. Load Model
    # We are running inside training_v2, so paths are relative to it
    model_path = Path("models/disease_detector_best.keras")
    print(f"[*] Loading {model_path}...")
    try:
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
    except Exception as e:
        print(f"[!] Load failed: {e}")
        # Try absolute path just in case
        abs_path = cfg.MODEL_DIR / "disease_detector_best.keras"
        print(f"[*] Trying absolute path {abs_path}...")
        model = keras.models.load_model(abs_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)

    # 4. RESET HEAD LAYERS
    # The 'bias collapse' is likely in the Dense layers. We reset them to random init.
    print("[*] Resetting classification head weights to clear bias...")
    for layer in model.layers:
        if "dense" in layer.name or "predictions" in layer.name:
            reset_weights(layer)
            
    # 5. Compile with LOWER params
    # Unfreeze the last block of EfficientNet + Head
    base_model = model.layers[0] # Usually the backbone
    base_model.trainable = True
    # Freeze all except top 50 layers of backbone
    for layer in base_model.layers[:-50]:
        layer.trainable = False
        
    print(f"[*] Compiling with Gamma={cfg.FOCAL_LOSS_GAMMA}, LR=1e-4...")
    model.compile(
        optimizer=keras.optimizers.Adam(1e-4),
        loss=FocalLoss(alpha=cfg.FOCAL_LOSS_ALPHA, gamma=cfg.FOCAL_LOSS_GAMMA),
        metrics=["accuracy", keras.metrics.Recall(name="recall")]
    )
    
    # 6. Train
    print("[*] Starting correction training (10 epochs)...")
    callbacks = [
        ModelCheckpoint("models/disease_detector_corrected.keras", save_best_only=True, monitor="val_accuracy", verbose=1),
        EarlyStopping(patience=4, monitor="val_accuracy", restore_best_weights=True),
        CSVLogger("logs/correction_log.csv")
    ]
    
    history = model.fit(
        train_gen,
        epochs=10,
        validation_data=val_gen,
        class_weight=class_weights,
        callbacks=callbacks
    )
    
    print("[+] Correction complete. Saving as best model...")
    model.save("models/disease_detector_best.keras")

if __name__ == "__main__":
    finetune_correction()
