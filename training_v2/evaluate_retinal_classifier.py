"""
Evaluate the retinal_classifier.h5 model and generate precision, recall, F1-score graphs
"""
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, precision_recall_fscore_support
from pathlib import Path

from config import cfg

print("=" * 80)
print("EVALUATING RETINAL CLASSIFIER MODEL")
print("=" * 80)

# Load the retinal classifier model
model_path = cfg.MODEL_DIR / "retinal_classifier.h5"
if not model_path.exists():
    print(f"❌ Model not found: {model_path}")
    print("\nAvailable models:")
    for f in cfg.MODEL_DIR.glob("*.h5"):
        print(f"  - {f.name}")
    exit(1)

print(f"Loading model: {model_path}")
try:
    model = keras.models.load_model(model_path, compile=False)
    # Recompile the model
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\nTrying alternative loading method...")
    # Try loading with custom objects
    model = keras.models.load_model(model_path, compile=False)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("✓ Model loaded successfully\n")

# Setup validation data generator
print("Loading validation data...")
val_datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=cfg.VALIDATION_SPLIT
)

val_gen = val_datagen.flow_from_directory(
    directory=cfg.DATASET_DIR,
    target_size=(cfg.IMG_SIZE, cfg.IMG_SIZE),
    batch_size=cfg.BATCH_SIZE,
    class_mode="categorical",
    subset="validation",
    shuffle=False,
    seed=cfg.RANDOM_SEED
)

print(f"✓ Validation samples: {val_gen.samples}")
print(f"✓ Class mapping: {val_gen.class_indices}\n")

# Get predictions
print("Generating predictions...")
predictions = model.predict(val_gen, verbose=1)
predicted_classes = np.argmax(predictions, axis=1)
true_classes = val_gen.classes

# Get class names in correct order
class_names = [None] * cfg.NUM_CLASSES
for name, idx in val_gen.class_indices.items():
    class_names[idx] = name

print("✓ Predictions complete\n")

# Calculate metrics
print("Computing metrics...")
precision, recall, f1, support = precision_recall_fscore_support(
    true_classes, predicted_classes, average=None, zero_division=0
)

# Overall accuracy
overall_acc = np.mean(predicted_classes == true_classes)

print("\n" + "=" * 80)
print("CLASSIFICATION METRICS")
print("=" * 80)
for i, class_name in enumerate(class_names):
    print(f"{class_name:25s}: P={precision[i]:.4f}, R={recall[i]:.4f}, F1={f1[i]:.4f}, Support={support[i]}")
print(f"\n{'Overall Accuracy':25s}: {overall_acc:.4f}")
print("=" * 80)

# Create visualization
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Retinal Classifier Model - Performance Metrics', 
             fontsize=16, fontweight='bold')

x = np.arange(len(class_names))
width = 0.25

# Plot 1: All metrics comparison
ax1 = axes[0, 0]
ax1.bar(x - width, precision, width, label='Precision', color='skyblue')
ax1.bar(x, recall, width, label='Recall', color='lightcoral')
ax1.bar(x + width, f1, width, label='F1-Score', color='lightgreen')
ax1.set_xlabel('Class', fontsize=12)
ax1.set_ylabel('Score', fontsize=12)
ax1.set_title('Precision, Recall, F1-Score by Class', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(class_names, rotation=15, ha='right')
ax1.legend()
ax1.grid(True, alpha=0.3, axis='y')
ax1.set_ylim([0, 1.1])

# Add value labels
for i in range(len(class_names)):
    if precision[i] > 0:
        ax1.text(i - width, precision[i] + 0.02, f'{precision[i]:.2f}', 
                ha='center', va='bottom', fontsize=9)
    if recall[i] > 0:
        ax1.text(i, recall[i] + 0.02, f'{recall[i]:.2f}', 
                ha='center', va='bottom', fontsize=9)
    if f1[i] > 0:
        ax1.text(i + width, f1[i] + 0.02, f'{f1[i]:.2f}', 
                ha='center', va='bottom', fontsize=9)

# Plot 2: Precision only
ax2 = axes[0, 1]
bars = ax2.bar(class_names, precision, color='skyblue', edgecolor='black', linewidth=1.5)
ax2.set_ylabel('Precision', fontsize=12)
ax2.set_title('Precision by Class', fontsize=14, fontweight='bold')
ax2.set_xticklabels(class_names, rotation=15, ha='right')
ax2.grid(True, alpha=0.3, axis='y')
ax2.set_ylim([0, 1.1])
for i, bar in enumerate(bars):
    height = bar.get_height()
    if height > 0:
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)

# Plot 3: Recall only
ax3 = axes[1, 0]
bars = ax3.bar(class_names, recall, color='lightcoral', edgecolor='black', linewidth=1.5)
ax3.set_ylabel('Recall', fontsize=12)
ax3.set_title('Recall by Class', fontsize=14, fontweight='bold')
ax3.set_xticklabels(class_names, rotation=15, ha='right')
ax3.grid(True, alpha=0.3, axis='y')
ax3.set_ylim([0, 1.1])
for i, bar in enumerate(bars):
    height = bar.get_height()
    if height > 0:
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)

# Plot 4: F1-Score only
ax4 = axes[1, 1]
bars = ax4.bar(class_names, f1, color='lightgreen', edgecolor='black', linewidth=1.5)
ax4.set_ylabel('F1-Score', fontsize=12)
ax4.set_title('F1-Score by Class', fontsize=14, fontweight='bold')
ax4.set_xticklabels(class_names, rotation=15, ha='right')
ax4.grid(True, alpha=0.3, axis='y')
ax4.set_ylim([0, 1.1])
for i, bar in enumerate(bars):
    height = bar.get_height()
    if height > 0:
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{height:.2f}', ha='center', va='bottom', fontsize=10)

# Add summary text
summary_text = f"""
Overall Accuracy: {overall_acc:.2%}
Macro Avg Precision: {np.mean(precision):.4f}
Macro Avg Recall: {np.mean(recall):.4f}
Macro Avg F1-Score: {np.mean(f1):.4f}
"""
fig.text(0.99, 0.01, summary_text, fontsize=11, 
         bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.8},
         verticalalignment='bottom', horizontalalignment='right',
         family='monospace', fontweight='bold')

plt.tight_layout()

# Save the figure
output_dir = cfg.EVAL_DIR
output_file = output_dir / "retinal_classifier_metrics.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✓ Metrics graph saved to: {output_file}")

plt.show()
