
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.applications import EfficientNetB3
from pathlib import Path

# Need FocalLoss because it might be needed for loading if compiled (though we'll try to avoid)
class FocalLoss(keras.losses.Loss):
    def __init__(self, alpha=0.25, gamma=2.0, **kwargs):
        super().__init__(**kwargs)
        self.alpha = alpha
        self.gamma = gamma
    def call(self, y_true, y_pred):
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        cross_entropy = -y_true * tf.math.log(y_pred)
        focal_weight = self.alpha * tf.pow(1.0 - y_pred, self.gamma)
        focal_loss = focal_weight * cross_entropy
        return tf.reduce_sum(focal_loss, axis=-1)
    def get_config(self):
        config = super().get_config()
        config.update({"alpha": self.alpha, "gamma": self.gamma})
        return config

def build_detector():
    IMG_SIZE = 300
    L2_REG = 0.0015
    DROPOUT = 0.4
    
    base_model = EfficientNetB3(
        include_top=False,
        weights=None, # No need for imagenet weights here as we load ours
        input_shape=(IMG_SIZE, IMG_SIZE, 3)
    )
    
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, kernel_regularizer=regularizers.l2(L2_REG)),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(DROPOUT),
        layers.BatchNormalization(),
        layers.Dense(256, kernel_regularizer=regularizers.l2(L2_REG)),
        layers.LeakyReLU(alpha=0.1),
        layers.Dropout(DROPOUT),
        layers.Dense(4, activation="softmax")
    ], name="RetinalDiseaseDetector")
    return model

def convert():
    h5_path = "training_v2/models/disease_detector_best.h5"
    target_path = "training_v2/models/disease_detector_best.keras"
    
    if not os.path.exists(h5_path):
        print(f"Error: {h5_path} not found.")
        return

    print(f"Loading weights from {h5_path}...")
    try:
        model = build_detector()
        # Using by_name=True is often safer for complex models
        model.load_weights(h5_path, by_name=True)
        print("Weights loaded successfully.")
        model.save(target_path)
        print(f"Successfully saved to {target_path}")
    except Exception as e:
        print(f"Failed: {e}")

if __name__ == "__main__":
    convert()
