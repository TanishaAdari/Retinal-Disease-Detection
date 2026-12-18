"""
Retinal Image Validator
Validates if uploaded images are retinal fundus images using the retinal_classifier model
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import logging
from pathlib import Path

from config.app_config import app_config

logger = logging.getLogger(__name__)


class RetinalImageValidator:
    """Validates if an image is a retinal fundus image"""
    
    def __init__(self):
        self.model = None
        self.img_size = app_config.RETINAL_IMG_SIZE
        self.threshold = app_config.RETINAL_THRESHOLD
        self._load_model()
    
    def _load_model(self):
        """Load the retinal classifier model"""
        try:
            model_path = app_config.RETINAL_CLASSIFIER_PATH
            if not model_path.exists():
                raise FileNotFoundError(f"Retinal classifier model not found at {model_path}")
            
            logger.info(f"Loading retinal classifier from {model_path}")
            # Standard Keras 3 loading
            self.model = keras.models.load_model(str(model_path), compile=False)
            self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            logger.info("Retinal classifier loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading retinal classifier: {e}")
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
            
            # Convert to array and normalize
            img_array = np.array(img, dtype=np.float32)
            img_array = img_array / 255.0
            
            # Add batch dimension
            img_array = np.expand_dims(img_array, axis=0)
            
            return img_array
            
        except Exception as e:
            logger.error(f"Error preprocessing image: {e}")
            raise
    
    def validate(self, image_path):
        """
        Validate if the image is a retinal fundus image
        
        Args:
            image_path: Path to the image file
            
        Returns:
            dict: {
                'is_retinal': bool,
                'confidence': float,
                'message': str
            }
        """
        try:
            # Preprocess image
            img_array = self.preprocess_image(image_path)
            
            # Get prediction
            prediction = self.model.predict(img_array, verbose=0)
            confidence = float(prediction[0][0])
            
            # Determine if retinal (assuming model outputs 1 for retinal, 0 for non-retinal)
            is_retinal = confidence >= self.threshold
            
            log_msg = f"Validation result: {'RETINAL' if is_retinal else 'NON-RETINAL'} (confidence: {confidence:.4f}, threshold: {self.threshold})"
            logger.info(log_msg)
            
            if is_retinal:
                message = f"Valid retinal fundus image detected (confidence: {confidence:.2%})"
            else:
                message = f"Not a retinal fundus image (confidence: {(1-confidence) if confidence < 0.5 else confidence:.2%})"
            
            logger.info(f"User message: {message}")
            
            return {
                'is_retinal': is_retinal,
                'confidence': confidence,
                'message': message
            }
            
        except Exception as e:
            logger.error(f"Error during validation: {e}")
            return {
                'is_retinal': False,
                'confidence': 0.0,
                'message': f"Error validating image: {str(e)}"
            }


# Global validator instance
_validator = None

def get_validator():
    """Get or create the global validator instance"""
    global _validator
    if _validator is None:
        _validator = RetinalImageValidator()
    return _validator
