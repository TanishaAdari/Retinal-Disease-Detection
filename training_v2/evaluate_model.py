"""
Model Evaluation Script for Retinal Disease Detector

Provides comprehensive evaluation metrics:
- Per-class accuracy, precision, recall, F1-score
- Confusion matrix visualization
- ROC curves and AUC per class
- Detailed classification report
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    roc_curve, auc, roc_auc_score,
    precision_recall_fscore_support
)
from sklearn.preprocessing import label_binarize
import argparse
from pathlib import Path
from datetime import datetime

from config import cfg

# ================= FOCAL LOSS (Custom Loss Function) =================
class FocalLoss(keras.losses.Loss):
    """
    Focal Loss for addressing class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Args:
        alpha: Weighting factor in range (0,1) to balance positive/negative examples
        gamma: Exponent of the modulating factor (1 - p_t)^gamma (default: 3.0)
    
    Reference: https://arxiv.org/abs/1708.02002
    """
    def __init__(self, alpha=None, gamma=None, **kwargs):
        super().__init__(**kwargs)
        # Use config values as defaults
        self.alpha = alpha if alpha is not None else cfg.FOCAL_LOSS_ALPHA
        self.gamma = gamma if gamma is not None else cfg.FOCAL_LOSS_GAMMA
    
    def call(self, y_true, y_pred):
        # Clip predictions to prevent log(0)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        
        # Calculate cross entropy
        cross_entropy = -y_true * tf.math.log(y_pred)
        
        # Calculate focal loss
        focal_weight = self.alpha * tf.pow(1.0 - y_pred, self.gamma)
        focal_loss = focal_weight * cross_entropy
        
        return tf.reduce_sum(focal_loss, axis=-1)
    
    def get_config(self):
        """Required for model serialization/deserialization"""
        config = super().get_config()
        config.update({
            "alpha": self.alpha,
            "gamma": self.gamma
        })
        return config

def evaluate_model(model_path, save_results=True):
    """
    Evaluate a trained model on validation data
    
    Args:
        model_path: Path to saved model (.h5 file)
        save_results: Whether to save plots and reports
    """
    
    print("=" * 80)
    print("RETINAL DISEASE DETECTOR - MODEL EVALUATION")
    print("=" * 80)
    print(f"Model: {model_path}")
    print(f"Dataset: {cfg.DATASET_DIR}")
    
    # Load model with custom loss function
    print("\n[1/5] Loading model...")
    model = keras.models.load_model(
        model_path,
        custom_objects={'FocalLoss': FocalLoss}
    )
    print(f"[+] Model loaded successfully")
    
    # Setup validation data generator
    print("\n[2/5] Loading validation data...")
    val_datagen = ImageDataGenerator(
        # rescale=1./255, # REMOVED: Match training config (EfficientNet expects 0-255)
        validation_split=cfg.VALIDATION_SPLIT
    )
    
    val_gen = val_datagen.flow_from_directory(
        directory=cfg.DATASET_DIR,
        target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=cfg.BATCH_SIZE,
        class_mode="categorical",
        subset="validation",
        shuffle=False,  # Important for consistent evaluation
        seed=cfg.RANDOM_SEED
    )
    
    print(f"[+] Validation samples: {val_gen.samples}")
    print(f"[+] Class mapping: {val_gen.class_indices}")
    
    # Get predictions
    print("\n[3/5] Generating predictions...")
    predictions = model.predict(val_gen, verbose=1)
    predicted_classes = np.argmax(predictions, axis=1)
    true_classes = val_gen.classes
    
    # Get class names in correct order
    class_names = [None] * cfg.NUM_CLASSES
    for name, idx in val_gen.class_indices.items():
        class_names[idx] = name
    
    print(f"[+] Predictions generated for {len(predicted_classes)} samples")
    
    # ================= METRICS =================
    print("\n[4/5] Computing metrics...")
    
    # Classification report
    report = classification_report(
        true_classes, 
        predicted_classes, 
        target_names=class_names,
        digits=4
    )
    
    print("\n" + "=" * 80)
    print("CLASSIFICATION REPORT")
    print("=" * 80)
    print(report)
    
    # Confusion matrix
    cm = confusion_matrix(true_classes, predicted_classes)
    
    # Per-class accuracy
    print("\n" + "=" * 80)
    print("PER-CLASS ACCURACY")
    print("=" * 80)
    for i, class_name in enumerate(class_names):
        class_acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
        print(f"{class_name:25s}: {class_acc:.4f} ({cm[i, i]}/{cm[i].sum()})")
    
    # Overall accuracy
    overall_acc = np.trace(cm) / np.sum(cm)
    print(f"\n{'Overall Accuracy':25s}: {overall_acc:.4f}")
    
    # ================= VISUALIZATIONS =================
    if save_results:
        print("\n[5/5] Generating visualizations...")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = cfg.EVAL_DIR / f"eval_{timestamp}"
        results_dir.mkdir(exist_ok=True)
        
        # 1. Confusion Matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'}
        )
        plt.title('Confusion Matrix - Retinal Disease Detector', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        cm_file = results_dir / "confusion_matrix.png"
        plt.savefig(cm_file, dpi=150, bbox_inches='tight')
        print(f"[+] Confusion matrix saved: {cm_file}")
        plt.close()
        
        # 2. Normalized Confusion Matrix
        plt.figure(figsize=(10, 8))
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        sns.heatmap(
            cm_normalized, 
            annot=True, 
            fmt='.2%', 
            cmap='RdYlGn',
            xticklabels=class_names,
            yticklabels=class_names,
            vmin=0, 
            vmax=1,
            cbar_kws={'label': 'Percentage'}
        )
        plt.title('Normalized Confusion Matrix (% of True Class)', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        cm_norm_file = results_dir / "confusion_matrix_normalized.png"
        plt.savefig(cm_norm_file, dpi=150, bbox_inches='tight')
        print(f"[+] Normalized confusion matrix saved: {cm_norm_file}")
        plt.close()
        
        # 3. ROC Curves
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('ROC Curves - Per Class', fontsize=16, fontweight='bold')
        
        # Binarize labels for ROC
        y_true_bin = label_binarize(true_classes, classes=range(cfg.NUM_CLASSES))
        
        for i, (class_name, ax) in enumerate(zip(class_names, axes.flat)):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], predictions[:, i])
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, color='darkorange', lw=2, 
                   label=f'ROC curve (AUC = {roc_auc:.4f})')
            ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
            ax.set_xlim([0.0, 1.0])
            ax.set_ylim([0.0, 1.05])
            ax.set_xlabel('False Positive Rate')
            ax.set_ylabel('True Positive Rate')
            ax.set_title(f'{class_name}', fontweight='bold')
            ax.legend(loc="lower right")
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        roc_file = results_dir / "roc_curves.png"
        plt.savefig(roc_file, dpi=150, bbox_inches='tight')
        print(f"[+] ROC curves saved: {roc_file}")
        plt.close()
        
        # 4. Per-class metrics bar chart
        precision, recall, f1, support = precision_recall_fscore_support(
            true_classes, predicted_classes, average=None
        )
        
        x = np.arange(len(class_names))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, precision, width, label='Precision', color='skyblue')
        ax.bar(x, recall, width, label='Recall', color='lightcoral')
        ax.bar(x + width, f1, width, label='F1-Score', color='lightgreen')
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Per-Class Metrics Comparison', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=15, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        ax.set_ylim([0, 1.1])
        
        # Add value labels on bars
        for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
            ax.text(i - width, p + 0.02, f'{p:.2f}', ha='center', va='bottom', fontsize=9)
            ax.text(i, r + 0.02, f'{r:.2f}', ha='center', va='bottom', fontsize=9)
            ax.text(i + width, f + 0.02, f'{f:.2f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        metrics_file = results_dir / "per_class_metrics.png"
        plt.savefig(metrics_file, dpi=150, bbox_inches='tight')
        print(f"[+] Per-class metrics chart saved: {metrics_file}")
        plt.close()
        
        # 5. Save text report
        report_file = results_dir / "evaluation_report.txt"
        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("RETINAL DISEASE DETECTOR - EVALUATION REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Model: {model_path}\n")
            f.write(f"Validation samples: {val_gen.samples}\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("CLASSIFICATION REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(report + "\n\n")
            
            f.write("=" * 80 + "\n")
            f.write("CONFUSION MATRIX\n")
            f.write("=" * 80 + "\n")
            f.write("True \\ Pred  " + "  ".join([f"{name:>8s}" for name in class_names]) + "\n")
            for i, class_name in enumerate(class_names):
                f.write(f"{class_name:12s}  " + "  ".join([f"{cm[i, j]:8d}" for j in range(cfg.NUM_CLASSES)]) + "\n")
            
            f.write("\n" + "=" * 80 + "\n")
            f.write("PER-CLASS ACCURACY\n")
            f.write("=" * 80 + "\n")
            for i, class_name in enumerate(class_names):
                class_acc = cm[i, i] / cm[i].sum() if cm[i].sum() > 0 else 0
                f.write(f"{class_name:25s}: {class_acc:.4f} ({cm[i, i]}/{cm[i].sum()})\n")
            
            f.write(f"\n{'Overall Accuracy':25s}: {overall_acc:.4f}\n")
        
        print(f"[+] Evaluation report saved: {report_file}")
        
        print(f"\n📁 All results saved to: {results_dir}")
    
    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE!")
    print("=" * 80)
    
    return {
        'accuracy': overall_acc,
        'confusion_matrix': cm,
        'classification_report': report,
        'predictions': predictions,
        'predicted_classes': predicted_classes,
        'true_classes': true_classes
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Retinal Disease Detector")
    parser.add_argument(
        '--model', 
        type=str, 
        default=str(cfg.MODEL_DIR / cfg.FINETUNED_MODEL_NAME),
        help='Path to model file (.h5)'
    )
    parser.add_argument(
        '--no-save', 
        action='store_true',
        help='Do not save results to disk'
    )
    
    args = parser.parse_args()
    
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"❌ Error: Model file not found: {model_path}")
        print(f"\nAvailable models in {cfg.MODEL_DIR}:")
        if cfg.MODEL_DIR.exists():
            for f in cfg.MODEL_DIR.glob("*.h5"):
                print(f"  - {f.name}")
        exit(1)
    
    evaluate_model(model_path, save_results=not args.no_save)
