# Retinal Disease Detector - Training v2

Production-ready training pipeline for 4-class retinal disease classification.

## 📋 Classes
- **AMD** (Age-related Macular Degeneration)
- **Diabetic Retinopathy**
- **Glaucoma**
- **Normal**

## 🚀 Quick Start

### 1. Train the Model
```bash
cd c:\Users\hp\OneDrive\Desktop\MajorProject2\training_v2
python train_disease_detector_v2.py
```

### 2. Evaluate the Model
```bash
python evaluate_model.py
```

## 📁 Project Structure
```
training_v2/
├── config.py                          # Configuration settings
├── train_disease_detector_v2.py       # Main training script
├── evaluate_model.py                  # Evaluation script
├── datasets/
│   └── retinal_4class/               # Dataset (4 class folders)
├── models/                           # Saved models (.h5 files)
├── logs/                             # Training logs, CSVs, plots
└── evaluation_results/               # Evaluation reports & plots
```

## ⚙️ Key Features

### Anti-Overfitting Measures
- **Dropout**: 0.5 (50% dropout rate)
- **L2 Regularization**: 0.01 weight decay
- **Early Stopping**: Patience of 10 epochs
- **Data Augmentation**: Rotation, zoom, shift, brightness
- **Learning Rate Reduction**: Automatic LR decay on plateau

### Class Imbalance Handling
- **Class Weights**: Automatically computed based on inverse frequency
- **Balanced Loss**: Minority classes (AMD, Glaucoma) weighted higher

### Training Strategy
- **Phase 1**: Train with frozen EfficientNetB3 base (40 epochs)
- **Phase 2**: Fine-tune last 40 layers (25 epochs)
- **Validation Split**: 20% of data

## 📊 Expected Results
- **Validation Accuracy**: 75-85%
- **Per-Class Recall**: All classes > 65%
- **Training Time**: 4-8 hours (CPU), 1-2 hours (GPU)

## 🔧 Configuration

Edit `config.py` to modify:
- Image size
- Batch size
- Learning rates
- Dropout rate
- Augmentation parameters
- Number of epochs

## 📈 Monitoring Training

### View Training Plots
After training completes, check `logs/training_history_*.png` for:
- Accuracy curves
- Loss curves
- AUC curves
- Overfitting indicator (train-val gap)

### TensorBoard (Optional)
```bash
tensorboard --logdir=logs/
```

## 🎯 Evaluation Outputs

Running `evaluate_model.py` generates:
- **confusion_matrix.png**: Raw confusion matrix
- **confusion_matrix_normalized.png**: Percentage-based matrix
- **roc_curves.png**: ROC curves for all 4 classes
- **per_class_metrics.png**: Precision/Recall/F1 comparison
- **evaluation_report.txt**: Detailed text report

## 🐛 Troubleshooting

### Low Accuracy (<70%)
- Check class distribution in dataset
- Increase training epochs
- Adjust learning rate in `config.py`

### Overfitting (train >> val accuracy)
- Increase dropout rate in `config.py`
- Increase L2 regularization
- Add more data augmentation

### Out of Memory
- Reduce `BATCH_SIZE` in `config.py`
- Reduce `IMG_SIZE` to 224

## 📝 Notes

- **Reproducibility**: Random seed set to 42
- **Best Model**: Automatically saved based on validation AUC
- **Logs**: All training runs logged with timestamps
