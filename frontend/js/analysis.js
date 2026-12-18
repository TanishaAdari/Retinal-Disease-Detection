// Analysis Page JavaScript
// Handles the complete workflow: patient info → image upload → validation → prediction → results

const API_BASE_URL = 'http://localhost:5000/api';

// State management
const state = {
    patientInfo: {
        name: '',
        age: null
    },
    uploadedImage: null,
    imagePath: null,
    validationResult: null,
    predictionResult: null,
    diseaseInfo: null
};

// DOM Elements
const elements = {
    // Steps
    step1: document.getElementById('step-1'),
    step2: document.getElementById('step-2'),
    step3: document.getElementById('step-3'),
    step4: document.getElementById('step-4'),

    // Step indicators
    stepIndicator1: document.getElementById('step-indicator-1'),
    stepIndicator2: document.getElementById('step-indicator-2'),
    stepIndicator3: document.getElementById('step-indicator-3'),
    stepIndicator4: document.getElementById('step-indicator-4'),

    // Forms and inputs
    patientForm: document.getElementById('patient-form'),
    patientName: document.getElementById('patient-name'),
    patientAge: document.getElementById('patient-age'),

    // Image upload
    uploadArea: document.getElementById('upload-area'),
    imageInput: document.getElementById('image-input'),
    browseBtn: document.getElementById('browse-btn'),
    imagePreview: document.getElementById('image-preview'),
    previewImg: document.getElementById('preview-img'),
    changeImageBtn: document.getElementById('change-image-btn'),
    validateBtn: document.getElementById('validate-btn'),

    // Navigation
    backToStep1: document.getElementById('back-to-step1'),

    // Progress
    progressText: document.getElementById('progress-text'),
    progressFill: document.getElementById('progress-fill'),

    // Results
    resultName: document.getElementById('result-name'),
    resultAge: document.getElementById('result-age'),
    resultDate: document.getElementById('result-date'),
    resultImage: document.getElementById('result-image'),
    diagnosisCard: document.getElementById('diagnosis-card'),
    diagnosisName: document.getElementById('diagnosis-name'),
    confidenceBadge: document.getElementById('confidence-badge'),
    diagnosisDescription: document.getElementById('diagnosis-description'),
    allPredictions: document.getElementById('all-predictions'),
    diseaseInfoContent: document.getElementById('disease-info-content'),
    downloadPdfBtn: document.getElementById('download-pdf-btn'),
    newAnalysisBtn: document.getElementById('new-analysis-btn'),

    // Alert
    alertContainer: document.getElementById('alert-container')
};

// Utility Functions
function showAlert(message, type = 'info') {
    const alertDiv = document.createElement('div');
    alertDiv.className = `alert alert-${type}`;
    alertDiv.textContent = message;
    elements.alertContainer.innerHTML = '';
    elements.alertContainer.appendChild(alertDiv);

    // Auto-dismiss after 5 seconds
    setTimeout(() => {
        alertDiv.remove();
    }, 5000);
}

function showStep(stepNumber) {
    // Hide all steps
    [elements.step1, elements.step2, elements.step3, elements.step4].forEach(step => {
        step.classList.add('hidden');
    });

    // Show target step
    const targetStep = elements[`step${stepNumber}`];
    if (targetStep) {
        targetStep.classList.remove('hidden');
    }

    // Update step indicators
    [elements.stepIndicator1, elements.stepIndicator2, elements.stepIndicator3, elements.stepIndicator4].forEach((indicator, index) => {
        indicator.classList.remove('active', 'completed');
        if (index + 1 < stepNumber) {
            indicator.classList.add('completed');
        } else if (index + 1 === stepNumber) {
            indicator.classList.add('active');
        }
    });

    // Scroll to top
    window.scrollTo({ top: 0, behavior: 'smooth' });
}

function updateProgress(text, percentage) {
    elements.progressText.textContent = text;
    elements.progressFill.style.width = `${percentage}%`;
}

// Step 1: Patient Information
elements.patientForm.addEventListener('submit', (e) => {
    e.preventDefault();

    const name = elements.patientName.value.trim();
    const age = parseInt(elements.patientAge.value);

    if (!name || !age || age < 1 || age > 120) {
        showAlert('Please enter valid patient information', 'error');
        return;
    }

    state.patientInfo = { name, age };
    showStep(2);
});

// Step 2: Image Upload
elements.browseBtn.addEventListener('click', () => {
    elements.imageInput.click();
});

elements.uploadArea.addEventListener('click', () => {
    elements.imageInput.click();
});

elements.imageInput.addEventListener('change', handleImageSelect);

// Drag and drop
elements.uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    elements.uploadArea.classList.add('drag-over');
});

elements.uploadArea.addEventListener('dragleave', () => {
    elements.uploadArea.classList.remove('drag-over');
});

elements.uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    elements.uploadArea.classList.remove('drag-over');

    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleImageFile(files[0]);
    }
});

function handleImageSelect(e) {
    const file = e.target.files[0];
    if (file) {
        handleImageFile(file);
    }
}

function handleImageFile(file) {
    // Validate file type
    const validTypes = ['image/png', 'image/jpeg', 'image/jpg'];
    if (!validTypes.includes(file.type)) {
        showAlert('Please upload a PNG or JPEG image', 'error');
        return;
    }

    // Validate file size (16MB)
    if (file.size > 16 * 1024 * 1024) {
        showAlert('File size must be less than 16MB', 'error');
        return;
    }

    state.uploadedImage = file;

    // Show preview
    const reader = new FileReader();
    reader.onload = (e) => {
        elements.previewImg.src = e.target.result;
        elements.uploadArea.classList.add('hidden');
        elements.imagePreview.classList.remove('hidden');
        elements.validateBtn.disabled = false;
    };
    reader.readAsDataURL(file);
}

elements.changeImageBtn.addEventListener('click', () => {
    elements.uploadArea.classList.remove('hidden');
    elements.imagePreview.classList.add('hidden');
    elements.validateBtn.disabled = true;
    state.uploadedImage = null;
    elements.imageInput.value = '';
});

elements.backToStep1.addEventListener('click', () => {
    showStep(1);
});

// Step 3: Validation and Analysis
elements.validateBtn.addEventListener('click', async () => {
    showStep(3);

    try {
        // Step 1: Upload and validate image
        updateProgress('Uploading and validating image...', 20);
        const validationResult = await validateImage(state.uploadedImage);

        if (!validationResult.is_retinal) {
            showAlert('The uploaded image is not a retinal fundus image. Please upload a valid retinal scan.', 'error');
            setTimeout(() => showStep(2), 2000);
            return;
        }

        state.validationResult = validationResult;
        state.imagePath = validationResult.filepath;

        // Step 2: Predict disease
        updateProgress('Analyzing retinal image for diseases...', 60);
        const predictionResult = await predictDisease(
            state.imagePath,
            state.patientInfo.name,
            state.patientInfo.age
        );

        state.predictionResult = predictionResult;

        // Step 3: Get disease information
        updateProgress('Fetching disease information...', 90);
        const diseaseInfo = await getDiseaseInfo(predictionResult.predicted_class);
        state.diseaseInfo = diseaseInfo;

        updateProgress('Analysis complete!', 100);

        // Show results after a brief delay
        setTimeout(() => {
            displayResults();
            showStep(4);
        }, 1000);

    } catch (error) {
        console.error('Analysis error:', error);
        showAlert(`Error during analysis: ${error.message}`, 'error');
        setTimeout(() => showStep(2), 2000);
    }
});

// API Functions
async function validateImage(imageFile) {
    const formData = new FormData();
    formData.append('image', imageFile);

    const response = await fetch(`${API_BASE_URL}/validate-image`, {
        method: 'POST',
        body: formData
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Image validation failed');
    }

    return await response.json();
}

async function predictDisease(imagePath, patientName, patientAge) {
    const response = await fetch(`${API_BASE_URL}/predict`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify({
            image_path: imagePath,
            patient_name: patientName,
            patient_age: patientAge
        })
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Disease prediction failed');
    }

    return await response.json();
}

async function getDiseaseInfo(diseaseName) {
    const response = await fetch(`${API_BASE_URL}/disease-info/${diseaseName}`);

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Failed to fetch disease information');
    }

    return await response.json();
}

// Display Results
function displayResults() {
    // Patient info
    elements.resultName.textContent = state.patientInfo.name;
    elements.resultAge.textContent = `${state.patientInfo.age} years`;
    elements.resultDate.textContent = new Date().toLocaleDateString('en-US', {
        year: 'numeric',
        month: 'long',
        day: 'numeric'
    });

    // Retinal image
    elements.resultImage.src = elements.previewImg.src;

    // Diagnosis
    const predicted = state.predictionResult.predicted_class;
    const confidence = state.predictionResult.confidence;

    elements.diagnosisName.textContent = predicted.replace('_', ' ');
    elements.confidenceBadge.textContent = `${(confidence * 100).toFixed(1)}%`;
    elements.diagnosisDescription.textContent = state.diseaseInfo.description || '';

    // All predictions
    const allPreds = state.predictionResult.all_predictions;
    elements.allPredictions.innerHTML = '';

    Object.entries(allPreds)
        .sort((a, b) => b[1] - a[1])
        .forEach(([disease, conf]) => {
            const item = document.createElement('div');
            item.className = 'prediction-item';
            item.innerHTML = `
                <div class="prediction-header">
                    <span class="prediction-name">${disease.replace('_', ' ')}</span>
                    <span class="prediction-confidence">${(conf * 100).toFixed(1)}%</span>
                </div>
                <div class="prediction-bar">
                    <div class="prediction-bar-fill" style="width: ${conf * 100}%"></div>
                </div>
            `;
            elements.allPredictions.appendChild(item);
        });

    // Disease information
    displayDiseaseInfo();
}

function displayDiseaseInfo() {
    const info = state.diseaseInfo;
    let html = '';

    if (info.causes && info.causes.length > 0) {
        html += `
            <div class="disease-info-item">
                <h5>Common Causes</h5>
                <ul>
                    ${info.causes.map(cause => `<li>${cause}</li>`).join('')}
                </ul>
            </div>
        `;
    }

    if (info.symptoms && info.symptoms.length > 0) {
        html += `
            <div class="disease-info-item">
                <h5>Symptoms</h5>
                <ul>
                    ${info.symptoms.map(symptom => `<li>${symptom}</li>`).join('')}
                </ul>
            </div>
        `;
    }

    if (info.precautions && info.precautions.length > 0) {
        html += `
            <div class="disease-info-item">
                <h5>Precautions & Recommendations</h5>
                <ul>
                    ${info.precautions.map(precaution => `<li>${precaution}</li>`).join('')}
                </ul>
            </div>
        `;
    }

    if (info.treatment && info.treatment.length > 0) {
        html += `
            <div class="disease-info-item">
                <h5>Treatment Options</h5>
                <ul>
                    ${info.treatment.map(treatment => `<li>${treatment}</li>`).join('')}
                </ul>
            </div>
        `;
    }

    if (info.recommendations && info.recommendations.length > 0) {
        html += `
            <div class="disease-info-item">
                <h5>Recommendations</h5>
                <ul>
                    ${info.recommendations.map(rec => `<li>${rec}</li>`).join('')}
                </ul>
            </div>
        `;
    }

    elements.diseaseInfoContent.innerHTML = html;
}

// PDF Download
elements.downloadPdfBtn.addEventListener('click', async () => {
    try {
        elements.downloadPdfBtn.disabled = true;
        elements.downloadPdfBtn.textContent = '⏳ Generating PDF...';

        const response = await fetch(`${API_BASE_URL}/generate-report`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({
                patient_name: state.patientInfo.name,
                patient_age: state.patientInfo.age,
                image_path: state.imagePath,
                prediction_result: state.predictionResult
            })
        });

        if (!response.ok) {
            throw new Error('Failed to generate PDF report');
        }

        // Download the PDF
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `retinal_analysis_${state.patientInfo.name.replace(' ', '_')}.pdf`;
        document.body.appendChild(a);
        a.click();
        window.URL.revokeObjectURL(url);
        a.remove();

        showAlert('PDF report downloaded successfully!', 'success');

    } catch (error) {
        console.error('PDF generation error:', error);
        showAlert('Failed to generate PDF report', 'error');
    } finally {
        elements.downloadPdfBtn.disabled = false;
        elements.downloadPdfBtn.textContent = '📄 Download PDF Report';
    }
});

// New Analysis
elements.newAnalysisBtn.addEventListener('click', () => {
    // Reset state
    state.patientInfo = { name: '', age: null };
    state.uploadedImage = null;
    state.imagePath = null;
    state.validationResult = null;
    state.predictionResult = null;
    state.diseaseInfo = null;

    // Reset forms
    elements.patientForm.reset();
    elements.imageInput.value = '';
    elements.uploadArea.classList.remove('hidden');
    elements.imagePreview.classList.add('hidden');
    elements.validateBtn.disabled = true;
    elements.alertContainer.innerHTML = '';

    // Go to step 1
    showStep(1);
});

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    showStep(1);
});
