"""
Flask Backend API for Retinal Disease Analysis
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import logging
from pathlib import Path
import json
from datetime import datetime

from config.app_config import app_config
from utils.image_validator import get_validator
from utils.disease_predictor import get_predictor
from utils.pdf_generator import get_generator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__, static_folder='frontend', static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = app_config.MAX_CONTENT_LENGTH
app.config['SECRET_KEY'] = app_config.SECRET_KEY

# Enable CORS
CORS(app, resources={r"/api/*": {"origins": app_config.CORS_ORIGINS}})

# Load disease information
with open(app_config.DISEASE_INFO_PATH, 'r') as f:
    disease_info = json.load(f)


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app_config.ALLOWED_EXTENSIONS


@app.route('/')
def index():
    """Serve the main page"""
    return send_file('frontend/index.html')


@app.route('/analysis')
def analysis_page():
    """Serve the analysis page"""
    return send_file('frontend/analysis.html')


@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/validate-image', methods=['POST'])
def validate_image():
    """
    Validate if uploaded image is a retinal fundus image
    
    Expected: multipart/form-data with 'image' file
    Returns: {is_retinal: bool, confidence: float, message: str}
    """
    try:
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({
                'error': 'No image file provided'
            }), 400
        
        file = request.files['image']
        
        if file.filename == '':
            return jsonify({
                'error': 'No file selected'
            }), 400
        
        if not allowed_file(file.filename):
            return jsonify({
                'error': f'Invalid file type. Allowed types: {", ".join(app_config.ALLOWED_EXTENSIONS)}'
            }), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}_{filename}"
        filepath = app_config.UPLOAD_DIR / filename
        file.save(str(filepath))
        
        logger.info(f"Image uploaded: {filepath}")
        
        # Validate image
        validator = get_validator()
        result = validator.validate(str(filepath))
        
        # Add filepath to result for later use
        result['filepath'] = str(filepath)
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in validate_image: {e}")
        return jsonify({
            'error': f'Error processing image: {str(e)}'
        }), 500


@app.route('/api/predict', methods=['POST'])
def predict_disease():
    """
    Predict disease from retinal image
    
    Expected JSON: {
        'image_path': str,
        'patient_name': str,
        'patient_age': int
    }
    Returns: prediction results
    """
    try:
        data = request.get_json()
        
        # Validate input
        if not data or 'image_path' not in data:
            return jsonify({
                'error': 'Image path not provided'
            }), 400
        
        image_path = data['image_path']
        
        # Check if file exists
        if not Path(image_path).exists():
            return jsonify({
                'error': 'Image file not found'
            }), 404
        
        # Get prediction
        predictor = get_predictor()
        result = predictor.predict(image_path)
        
        # Add patient info if provided
        if 'patient_name' in data:
            result['patient_name'] = data['patient_name']
        if 'patient_age' in data:
            result['patient_age'] = data['patient_age']
        
        result['image_path'] = image_path
        
        return jsonify(result)
        
    except Exception as e:
        logger.error(f"Error in predict_disease: {e}")
        return jsonify({
            'error': f'Error predicting disease: {str(e)}'
        }), 500


@app.route('/api/generate-report', methods=['POST'])
def generate_report():
    """
    Generate PDF report
    
    Expected JSON: {
        'patient_name': str,
        'patient_age': int,
        'image_path': str,
        'prediction_result': dict
    }
    Returns: PDF file
    """
    try:
        data = request.get_json()
        
        # Validate input
        required_fields = ['patient_name', 'patient_age', 'image_path', 'prediction_result']
        for field in required_fields:
            if field not in data:
                return jsonify({
                    'error': f'Missing required field: {field}'
                }), 400
        
        # Prepare patient info
        patient_info = {
            'name': data['patient_name'],
            'age': data['patient_age']
        }
        
        # Generate PDF
        generator = get_generator()
        pdf_path = generator.generate_report(
            patient_info=patient_info,
            image_path=data['image_path'],
            prediction_result=data['prediction_result']
        )
        
        # Return PDF file
        return send_file(
            str(pdf_path),
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f"retinal_analysis_report_{patient_info['name'].replace(' ', '_')}.pdf"
        )
        
    except Exception as e:
        logger.error(f"Error in generate_report: {e}")
        return jsonify({
            'error': f'Error generating report: {str(e)}'
        }), 500


@app.route('/api/disease-info/<disease_name>', methods=['GET'])
def get_disease_info(disease_name):
    """
    Get disease information
    
    Returns: disease information JSON
    """
    try:
        if disease_name not in disease_info:
            return jsonify({
                'error': f'Disease information not found for: {disease_name}'
            }), 404
        
        return jsonify(disease_info[disease_name])
        
    except Exception as e:
        logger.error(f"Error in get_disease_info: {e}")
        return jsonify({
            'error': f'Error retrieving disease info: {str(e)}'
        }), 500


@app.route('/api/all-diseases', methods=['GET'])
def get_all_diseases():
    """Get information for all diseases"""
    try:
        return jsonify(disease_info)
    except Exception as e:
        logger.error(f"Error in get_all_diseases: {e}")
        return jsonify({
            'error': f'Error retrieving disease info: {str(e)}'
        }), 500


@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error"""
    return jsonify({
        'error': 'File too large. Maximum size is 16MB.'
    }), 413


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return jsonify({
        'error': 'Endpoint not found'
    }), 404


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    logger.error(f"Internal server error: {error}")
    return jsonify({
        'error': 'Internal server error'
    }), 500


if __name__ == '__main__':
    logger.info("=" * 80)
    logger.info("RETINAL DISEASE ANALYSIS API SERVER")
    logger.info("=" * 80)
    logger.info(f"Loading models...")
    
    # Pre-load models to check for errors
    try:
        validator = get_validator()
        predictor = get_predictor()
        generator = get_generator()
        logger.info("✓ All models loaded successfully")
    except Exception as e:
        logger.error(f"✗ Error loading models: {e}")
        import traceback
        logger.error(traceback.format_exc())
        exit(1)
    
    logger.info(f"Starting server on {app_config.HOST}:{app_config.PORT}")
    logger.info(f"Frontend will be available at: http://localhost:{app_config.PORT}")
    logger.info("=" * 80)
    
    app.run(
        host=app_config.HOST,
        port=app_config.PORT,
        debug=app_config.DEBUG
    )
