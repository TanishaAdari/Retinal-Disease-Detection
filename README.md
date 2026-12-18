# Retinal Disease Analysis Web Application

A professional web application for automated retinal disease detection using deep learning.

## Features

- **Retinal Image Validation**: Automatically validates if uploaded images are retinal fundus images
- **Disease Prediction**: Detects 4 conditions - AMD, Diabetic Retinopathy, Glaucoma, and Normal
- **PDF Reports**: Generates professional medical reports with predictions and recommendations
- **Educational Content**: Comprehensive information about retinal diseases
- **User-Friendly Interface**: Clean, professional, and responsive design

## Setup Instructions

### 1. Install Dependencies

```bash
# Navigate to project directory
cd MajorProject2

# Activate virtual environment
.\training_v2\venv\Scripts\activate

# Install backend dependencies
pip install -r requirements.txt
```

### 2. Verify Models

Ensure the following models exist in `training_v2/models/`:
- `retinal_classifier.h5` - For image validation
- `disease_detector_best.h5` - For disease prediction

### 3. Run the Application

```bash
# Start the Flask server
python app.py
```

The application will be available at: `http://localhost:5000`

## Project Structure

```
MajorProject2/
├── app.py                      # Flask backend API
├── requirements.txt            # Python dependencies
├── config/
│   └── app_config.py          # Application configuration
├── utils/
│   ├── image_validator.py     # Retinal image validation
│   ├── disease_predictor.py   # Disease prediction
│   └── pdf_generator.py       # PDF report generation
├── data/
│   └── disease_info.json      # Disease information database
├── frontend/                  # Web interface (HTML/CSS/JS)
├── uploads/                   # Temporary image uploads
├── reports/                   # Generated PDF reports
└── training_v2/              # Training code and models
```

## API Endpoints

- `GET /` - Main landing page
- `GET /analysis` - Analysis workflow page
- `POST /api/validate-image` - Validate retinal image
- `POST /api/predict` - Predict disease
- `POST /api/generate-report` - Generate PDF report
- `GET /api/disease-info/<disease>` - Get disease information
- `GET /api/all-diseases` - Get all disease information

## Usage

1. Open `http://localhost:5000` in your browser
2. Click "Start Analysis"
3. Enter patient name and age
4. Upload a retinal fundus image
5. Wait for validation and analysis
6. View results and download PDF report

## Supported Diseases

- **AMD** (Age-related Macular Degeneration)
- **Diabetic Retinopathy**
- **Glaucoma**
- **Normal** (Healthy retina)

## Important Notes

- This is a screening tool, not a diagnostic tool
- Always consult with a qualified ophthalmologist
- Maximum file size: 16MB
- Supported formats: PNG, JPG, JPEG

## License

For educational and research purposes only.
