import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import tensorflow as tf
from tensorflow import keras
from keras.models import load_model
from PIL import Image
from pathlib import Path

# --- Custom Loss for Disease Predictor ---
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

def test_bias():
    weights_path = Path("training_v2/models/disease_detector_best.keras")
    print(f"[*] Loading model from {weights_path}...")
    
    custom_objects = {'FocalLoss': FocalLoss}
    model = load_model(str(weights_path), custom_objects=custom_objects, compile=False)
    
    # Classes: ['AMD', 'Diabetic_Retinopathy', 'Glaucoma', 'Normal']
    class_names = ['AMD', 'Diabetic_Retinopathy', 'Glaucoma', 'Normal']
    
    print("\n--- BIAS TEST: ZERO INPUT ---")
    zero_img = np.zeros((1, 300, 300, 3), dtype=np.float32)
    preds = model.predict(zero_img, verbose=0)[0]
    print(f"Raw Probabilities (Black Image):")
    for name, p in zip(class_names, preds):
        print(f"  {name}: {p:.4f}")
        
    print("\n--- BIAS TEST: RANDOM NOISE ---")
    noise_img = np.random.rand(1, 300, 300, 3).astype(np.float32) * 255.0
    preds = model.predict(noise_img, verbose=0)[0]
    print(f"Raw Probabilities (Random Noise):")
    for name, p in zip(class_names, preds):
        print(f"  {name}: {p:.4f}")

    print("\n--- BIAS TEST: UPLOADS ---")
    upload_dir = Path("uploads")
    for img_path in list(upload_dir.glob("*.jpg"))[:5]:
        try:
            img = Image.open(img_path).convert('RGB')
            img = img.resize((300, 300))
            arr = np.array(img, dtype=np.float32)
            arr = np.expand_dims(arr, axis=0)
            
            preds = model.predict(arr, verbose=0)[0]
            pred_class = class_names[np.argmax(preds)]
            print(f"File: {img_path.name} -> {pred_class}")
            print(f"  Probs: {preds}")
        except Exception as e:
            print(f"Error processing {img_path.name}: {e}")

if __name__ == "__main__":
    test_bias()
