# Retinal Disease Detection System

An AI-powered web application that analyzes retinal fundus images and identifies common retinal conditions using deep learning.

## About the Project

The Retinal Disease Detection System is designed to help users analyze retinal images through an easy-to-use web interface.

The application uses two deep learning models to perform image validation and disease classification:

1. **Retinal Image Validation:** Checks whether the uploaded image is a retinal fundus image.
2. **Retinal Disease Classification:** Analyzes valid retinal images and classifies them into one of four categories.

The goal of this project is to demonstrate how artificial intelligence and deep learning can be applied to retinal image analysis.

## Diseases Detected

The system classifies retinal images into the following four categories:

| Category | Description |
|---|---|
| Normal | Retinal image without the target disease conditions |
| Diabetic Retinopathy (DR) | Retinal condition associated with diabetes |
| Glaucoma | Eye condition that can damage the optic nerve |
| Age-related Macular Degeneration (AMD) | Condition affecting the macula, responsible for central vision |

## How Does It Work?

The application follows a simple workflow:

1. The user opens the web application.
2. The user enters the required patient details.
3. A retinal fundus image is uploaded.
4. The image validation model checks whether the uploaded image is a retinal image.
5. If the image passes validation, the disease detection model analyzes it.
6. The application displays the predicted category.
7. A PDF report can be generated with the prediction and relevant information.

## Key Features

- **Retinal Image Validation:** Identifies whether the uploaded image is a retinal fundus image.
- **Multi-Class Disease Detection:** Classifies images into AMD, Diabetic Retinopathy, Glaucoma, and Normal.
- **AI-Based Analysis:** Uses deep learning models for image classification.
- **PDF Report Generation:** Creates downloadable reports containing analysis results.
- **Disease Information:** Provides educational information about the supported retinal conditions.
- **Responsive Web Interface:** Provides a user-friendly interface for uploading and analyzing images.

## Technologies Used

**Frontend**
- HTML5
- CSS3
- JavaScript

**Backend**
- Python
- Flask
- REST APIs

**Machine Learning and Image Processing**
- TensorFlow
- Keras
- EfficientNet
- OpenCV
- NumPy

**Other Tools**
- ReportLab for PDF generation
- Git and GitHub for version control

## Project Structure

```text
Retinal-Disease-Detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── config/
│   └── app_config.py
│
├── data/
│   └── disease_info.json
│
├── frontend/
│   ├── index.html
│   ├── analysis.html
│   ├── css/
│   │   ├── styles.css
│   │   └── analysis.css
│   └── js/
│       └── analysis.js
│
├── utils/
│   ├── image_validator.py
│   ├── disease_predictor.py
│   └── pdf_generator.py
│
└── training_v2/
    ├── models/
    │   ├── retinal_classifier.keras
    │   └── disease_detector_best.keras
    │
    ├── train_retinal_classifier.py
    ├── train_disease_detector_v2.py
    └── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/TanishaAdari/Retinal-Disease-Detection.git
```

### 2. Navigate to the Project Folder

```bash
cd Retinal-Disease-Detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Verify the Model Files

Make sure the following trained model files are available:

```text
training_v2/models/retinal_classifier.keras
training_v2/models/disease_detector_best.keras
```

These models are required for image validation and disease prediction.

### 7. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://localhost:5000
```

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Opens the home page |
| GET | `/analysis` | Opens the image analysis page |
| POST | `/api/validate-image` | Validates the uploaded retinal image |
| POST | `/api/predict` | Predicts the retinal disease category |
| POST | `/api/generate-report` | Generates a PDF report |
| GET | `/api/disease-info/<disease>` | Retrieves information about a disease |
| GET | `/api/all-diseases` | Retrieves information about all supported conditions |

## Important Notes

- This project is developed for educational and research purposes.
- The predictions are intended for screening and informational purposes only.
- The application is not a replacement for professional medical diagnosis.
- Users should consult a qualified ophthalmologist for medical evaluation.
- The trained model files must be available in the specified directory before running the application.

## Future Improvements

- Improve model performance using larger and more diverse datasets.
- Add support for additional retinal conditions.
- Enhance prediction visualization and reporting.
- Explore deployment for wider accessibility.

## Author

**Tanisha Adari**

B.Tech - Computer Science and Engineering (2026)

GitHub: [TanishaAdari](https://github.com/TanishaAdari)

## License

This project is intended for educational and research purposes.