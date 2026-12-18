"""
Disease Predictor
Predicts retinal diseases using the disease_detector model
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image
import logging
from pathlib import Path

from config.app_config import app_config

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

class PatchedDepthwiseConv2D(layers.DepthwiseConv2D):
    """
    Patched version of DepthwiseConv2D to handle Keras 3 deserialization issues 
    where 'groups' is passed as an unexpected keyword argument in some older H5 files.
    """
    def __init__(self, *args, **kwargs):
        # Remove groups if it's 1, as native DepthwiseConv2D handles it
        if kwargs.get('groups') == 1:
            kwargs.pop('groups')
        super().__init__(*args, **kwargs)

logger = logging.getLogger(__name__)


class DiseasePredictor:
    """Predicts retinal diseases from images"""
    
    def __init__(self):
        self.model = None
        self.img_size = app_config.DISEASE_IMG_SIZE
        self.class_names = app_config.CLASS_NAMES
        self._load_model()
    
    def _load_model(self):
        """Load the disease detector model"""
        try:
            model_path = app_config.DISEASE_DETECTOR_PATH
            if not model_path.exists():
                raise FileNotFoundError(f"Disease detector model not found at {model_path}")
            
            logger.info(f"Loading disease detector from {model_path}")
            custom_objects = {
                'FocalLoss': FocalLoss,
                'DepthwiseConv2D': PatchedDepthwiseConv2D
            }
            
            logger.info(f"Loading disease detector from {model_path}")
            # Standard Keras 3 loading with FocalLoss and Patched DepthwiseConv
            self.model = keras.models.load_model(
                str(model_path), 
                compile=False,
                custom_objects=custom_objects,
                safe_mode=False # Necessary for some older H5 files
            )
            self.model.compile(
                optimizer='adam',
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            logger.info("Disease detector loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading disease detector: {e}")
            raise
    
    def preprocess_image(self, image_path):
        """
        Preprocess image for model input
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image array
        """
        try:
            # Load and resize image
            img = Image.open(image_path).convert('RGB')
            img = img.resize((self.img_size, self.img_size), Image.Resampling.LANCZOS)
            
            # Convert to array (DO NOT NORMALIZE: model handles it internally)
            img_array = np.array(img, dtype=np.float32)
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def predict(self, image_path):
        """
        Predict disease from retinal image
        
        Args:
            image_path: Path to the retinal image file
            
        Returns:
            dict: {
                'predicted_class': str,
                'confidence': float,
                'all_predictions': dict of {class_name: confidence}
            }
        """
        try:
            # Preprocess image
            img_array = self.preprocess_image(image_path)
            
            # Get predictions
            predictions = self.model.predict(img_array, verbose=0)
            predictions = predictions[0]  # Remove batch dimension
            
            # Get predicted class
            predicted_idx = np.argmax(predictions)
            predicted_class = self.class_names[predicted_idx]
            confidence = float(predictions[predicted_idx])
            
            # Create dictionary of all predictions
            all_predictions = {
                self.class_names[i]: float(predictions[i])
                for i in range(len(self.class_names))
            }
            
            logger.info(f"Prediction: {predicted_class} (confidence: {confidence:.2%})")
            
            return {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'all_predictions': all_predictions
            }
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            raise


# Global predictor instance
_predictor = None

def get_predictor():
    """Get or create the global predictor instance"""
    global _predictor
    if _predictor is None:
        _predictor = DiseasePredictor()
    return _predictor
