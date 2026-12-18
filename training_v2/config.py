"""
Configuration File for Retinal Disease Detector
Centralized settings for easy modification
"""

from pathlib import Path
import os

class Config:
    """Training configuration"""
    
    # ================= PATHS =================
    BASE_DIR = Path(__file__).parent
    DATASET_DIR = BASE_DIR / "datasets" / "retinal_4class"
    MODEL_DIR = BASE_DIR / "models"
    LOGS_DIR = BASE_DIR / "logs"
    EVAL_DIR = BASE_DIR / "evaluation_results"
    
    # Create directories
    MODEL_DIR.mkdir(exist_ok=True)
    LOGS_DIR.mkdir(exist_ok=True)
    EVAL_DIR.mkdir(exist_ok=True)
    
    # ================= MODEL =================
    MODEL_NAME = "disease_detector_best.h5"
    FINETUNED_MODEL_NAME = "disease_detector_finetuned.h5"
    
    # Use EfficientNetB3 for better capacity (but not too large to overfit)
    BASE_MODEL = "EfficientNetB3"
    IMG_SIZE = 300  # EfficientNetB3 optimal size
    
    # ================= TRAINING =================
    BATCH_SIZE = 16  # Increased for more stable gradients with larger dataset
    EPOCHS_PHASE1 = 40  # Initial training with frozen base
    EPOCHS_PHASE2 = 25  # Fine-tuning
    
    LEARNING_RATE_PHASE1 = 5e-4  # Reduced for more stable initial learning
    LEARNING_RATE_PHASE2 = 1e-5  # Reduced for more careful fine-tuning
    
    VALIDATION_SPLIT = 0.2
    
    # ================= REGULARIZATION (Anti-Overfitting) =================
    DROPOUT_RATE = 0.3  # Reduced from 0.5 to prevent feature collapse
    L2_REGULARIZATION = 0.001  # Reduced from 0.003
    
    # Early stopping patience (stops if no improvement)
    EARLY_STOPPING_PATIENCE = 8
    
    # Learning rate reduction patience
    LR_REDUCE_PATIENCE = 5
    LR_REDUCE_FACTOR = 0.5
    MIN_LR = 1e-7
    
    # ================= DATA AUGMENTATION =================
    # Strong augmentation to prevent overfitting
    AUGMENTATION_CONFIG = {
        'rotation_range': 30,  # Slightly reduced
        'width_shift_range': 0.15,
        'height_shift_range': 0.15,
        'shear_range': 0.15,
        'zoom_range': 0.2, 
        'horizontal_flip': True,
        'vertical_flip': True,
        'brightness_range': [0.8, 1.2],
        'fill_mode': 'reflect'
    }
    
    # ================= FOCAL LOSS =================
    FOCAL_LOSS_ALPHA = 0.25  # Weighting factor for focal loss
    FOCAL_LOSS_GAMMA = 2.0  # Reduced from 3.0 to standard (prevents over-focus on outliers)
    
    # ================= CLASS INFO =================
    CLASS_NAMES = ['AMD', 'Diabetic_Retinopathy', 'Glaucoma', 'Normal']
    NUM_CLASSES = 4
    
    # ================= MISC =================
    RANDOM_SEED = 42
    VERBOSE = 1
    
    # Test mode (for quick verification)
    TEST_MODE = False
    TEST_STEPS_PER_EPOCH = 5
    TEST_VALIDATION_STEPS = 3

# Create global config instance
cfg = Config()
