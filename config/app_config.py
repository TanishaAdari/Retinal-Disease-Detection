"""
Application Configuration for Retinal Disease Analysis Web App
"""

from pathlib import Path
import os

class AppConfig:
    """Web application configuration"""
    
    # ================= PATHS =================
    BASE_DIR = Path(__file__).parent.parent
    TRAINING_DIR = BASE_DIR / "training_v2"
    
    # Model paths
    MODEL_DIR = TRAINING_DIR / "models"
    RETINAL_CLASSIFIER_PATH = MODEL_DIR / "retinal_classifier.keras"
    DISEASE_DETECTOR_PATH = MODEL_DIR / "disease_detector_best.keras"
    
    # Data paths
    DATA_DIR = BASE_DIR / "data"
    DISEASE_INFO_PATH = DATA_DIR / "disease_info.json"
    
    # Upload and output directories
    UPLOAD_DIR = BASE_DIR / "uploads"
    REPORTS_DIR = BASE_DIR / "reports"
    TEMP_DIR = BASE_DIR / "temp"
    
    # Create directories
    UPLOAD_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    TEMP_DIR.mkdir(exist_ok=True)
    DATA_DIR.mkdir(exist_ok=True)
    
    # ================= MODEL SETTINGS =================
    RETINAL_IMG_SIZE = 224  # EfficientNetB0 input size for classifier
    DISEASE_IMG_SIZE = 300  # EfficientNetB3 input size for detector
    RETINAL_THRESHOLD = 0.85  # Increased confidence threshold for stricter retinal validation
    
    # ================= API SETTINGS =================
    HOST = "0.0.0.0"
    PORT = 5000
    DEBUG = True
    
    # CORS settings
    CORS_ORIGINS = ["http://localhost:3000", "http://127.0.0.1:3000", "*"]
    
    # File upload settings
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16MB max file size
    ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
    
    # ================= PDF SETTINGS =================
    PDF_PAGE_SIZE = "A4"
    PDF_TITLE = "Retinal Disease Analysis Report"
    PDF_AUTHOR = "Retinal Analysis System"
    
    # ================= CLASS INFO =================
    CLASS_NAMES = ['AMD', 'Diabetic_Retinopathy', 'Glaucoma', 'Normal']
    NUM_CLASSES = 4
    
    # ================= SECURITY =================
    SECRET_KEY = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')
    
    # ================= CLEANUP =================
    # Auto-delete uploaded files after this many hours
    UPLOAD_RETENTION_HOURS = 24
    REPORT_RETENTION_HOURS = 48

# Create global config instance
app_config = AppConfig()
