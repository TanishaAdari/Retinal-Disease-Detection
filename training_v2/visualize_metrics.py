import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path
from config import cfg

# --- Custom Loss ---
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

def visualize_metrics():
    print("="*50)
    print("GENERATING FINAL PERFORMANCE GRAPHS")
    print("="*50)
    
    # 1. Load Model
    model_path = Path("models/disease_detector_best.keras")
    print(f"[*] Loading model: {model_path}...")
    try:
        model = keras.models.load_model(model_path, custom_objects={'FocalLoss': FocalLoss}, compile=False)
    except Exception as e:
        print(f"[!] Load failed: {e}")
        return

    # 2. Prepare Validation Data
    print("Preparing validation data...")
    val_datagen = ImageDataGenerator(validation_split=cfg.VALIDATION_SPLIT)
    val_gen = val_datagen.flow_from_directory(
        cfg.DATASET_DIR,
        target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
        batch_size=32,
        class_mode="categorical",
        subset="validation",
        shuffle=False
    )
    
    # 3. Predict & Calculate Metrics
    print("Predicting on validation set...")
    preds = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(preds, axis=1)
    y_true = val_gen.classes
    classes = list(val_gen.class_indices.keys())
    
    # Calculate Precision, Recall, F1 per class
    precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)))
    
    # 4. Plot 1: Bar Chart (Precision, Recall, F1 per Class)
    print("Generating 'per_class_metrics_final.png'...")
    plt.figure(figsize=(12, 6))
    x = np.arange(len(classes))
    width = 0.25
    
    plt.bar(x - width, precision, width, label='Precision', color='#3498db')
    plt.bar(x, recall, width, label='Recall', color='#2ecc71')
    plt.bar(x + width, f1, width, label='F1-Score', color='#e74c3c')
    
    plt.xlabel('Disease Class')
    plt.ylabel('Score (0.0 - 1.0)')
    plt.title('Final Model Performance by Class (Precision, Recall, F1)')
    plt.xticks(x, classes)
    plt.legend()
    plt.ylim(0, 1.1)
    
    # Add value labels
    def add_labels(rects):
        for rect in rects:
            height = rect.get_height()
            plt.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),  # 3 points vertical offset
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    add_labels(plt.gca().containers[0]) # Precision
    add_labels(plt.gca().containers[1]) # Recall
    add_labels(plt.gca().containers[2]) # F1
    
    plt.tight_layout()
    plt.savefig('evaluation_results/per_class_metrics_final.png')
    print("[+] Saved: evaluation_results/per_class_metrics_final.png")
    
    # 5. Plot 2: Confusion Matrix Heatmap
    print("Generating 'confusion_matrix_final.png'...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Final Confusion Matrix')
    plt.tight_layout()
    plt.savefig('evaluation_results/confusion_matrix_final.png')
    print("[+] Saved: evaluation_results/confusion_matrix_final.png")

    # 6. Plot 3: Training History (Combined)
    # Since we have multiple log files, we can try to stitch them or just show the final Stabilization run
    print("Generating 'training_history_final.png' (Stabilization Phase)...")
    try:
        import pandas as pd
        log_path = "logs/stabilize_log.csv"
        if os.path.exists(log_path):
            df = pd.read_csv(log_path)
            plt.figure(figsize=(12, 5))
            
            # Loss
            plt.subplot(1, 2, 1)
            plt.plot(df['loss'], label='Train Loss')
            plt.plot(df['val_loss'], label='Val Loss')
            plt.title('Stabilization Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            # Recall (Our main metric)
            plt.subplot(1, 2, 2)
            plt.plot(df['recall'], label='Train Recall')
            plt.plot(df['val_recall'], label='Val Recall')
            plt.title('Stabilization Recall')
            plt.xlabel('Epoch')
            plt.ylabel('Recall')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig('evaluation_results/training_history_final.png')
            print("[+] Saved: evaluation_results/training_history_final.png")
        else:
            print("[-] Stabilization log not found, skipping history plot.")
    except Exception as e:
        print(f"[-] Could not plot history: {e}")

if __name__ == "__main__":
    visualize_metrics()
