import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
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

def check_confusion():
    print("Loading model...")
    model_path = "models/disease_detector_best.keras"
    try:
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
    except:
        model_path = "training_v2/models/disease_detector_best.keras"
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
        
    print("Preparing validation data...")
    val_datagen = ImageDataGenerator(validation_split=cfg.VALIDATION_SPLIT)
    val_gen = val_datagen.flow_from_directory(
        cfg.DATASET_DIR,
        target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=32,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    
    print("Predicting...")
    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=cfg.CLASS_NAMES))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    check_confusion()
