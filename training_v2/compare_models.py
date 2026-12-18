"""
Compare two model evaluation results with precision, recall, F1-score graphs
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Model 1: Old model (predicting only Normal)
# From evaluation: eval_20260206_105616
model1_name = "Model 1: Before Retraining\n(Predicts only Normal)"
model1_precision = [0.0000, 0.0000, 0.0000, 0.4329]  # AMD, DR, Glaucoma, Normal
model1_recall = [0.0000, 0.0000, 0.0000, 1.0000]
model1_f1 = [0.0000, 0.0000, 0.0000, 0.6042]
model1_accuracy = 0.4329

# Model 2: Current model (predicting only Glaucoma)
# From evaluation: eval_20260206_180911
model2_name = "Model 2: After Retraining\n(Predicts only Glaucoma)"
model2_precision = [0.0000, 0.0000, 0.2531, 0.0000]  # AMD, DR, Glaucoma, Normal
model2_recall = [0.0000, 0.0000, 1.0000, 0.0000]
model2_f1 = [0.0000, 0.0000, 0.4039, 0.0000]
model2_accuracy = 0.2531

class_names = ['AMD', 'Diabetic\nRetinopathy', 'Glaucoma', 'Normal']
x = np.arange(len(class_names))
width = 0.35

# Create figure with 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Model Performance Comparison - Retinal Disease Detector', 
             fontsize=16, fontweight='bold', y=0.995)

# ============= Precision Comparison =============
ax1 = axes[0, 0]
bars1 = ax1.bar(x - width/2, model1_precision, width, label=model1_name, 
                color='skyblue', edgecolor='black', linewidth=1.5)
bars2 = ax1.bar(x + width/2, model2_precision, width, label=model2_name, 
                color='lightcoral', edgecolor='black', linewidth=1.5)

ax1.set_xlabel('Class', fontsize=12, fontweight='bold')
ax1.set_ylabel('Precision', fontsize=12, fontweight='bold')
ax1.set_title('Precision Comparison', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(class_names, fontsize=10)
ax1.legend(fontsize=9, loc='upper right')
ax1.set_ylim([0, 1.1])
ax1.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# ============= Recall Comparison =============
ax2 = axes[0, 1]
bars1 = ax2.bar(x - width/2, model1_recall, width, label=model1_name, 
                color='skyblue', edgecolor='black', linewidth=1.5)
bars2 = ax2.bar(x + width/2, model2_recall, width, label=model2_name, 
                color='lightcoral', edgecolor='black', linewidth=1.5)

ax2.set_xlabel('Class', fontsize=12, fontweight='bold')
ax2.set_ylabel('Recall', fontsize=12, fontweight='bold')
ax2.set_title('Recall Comparison', fontsize=14, fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(class_names, fontsize=10)
ax2.legend(fontsize=9, loc='upper right')
ax2.set_ylim([0, 1.1])
ax2.grid(True, alpha=0.3, axis='y')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# ============= F1-Score Comparison =============
ax3 = axes[1, 0]
bars1 = ax3.bar(x - width/2, model1_f1, width, label=model1_name, 
                color='skyblue', edgecolor='black', linewidth=1.5)
bars2 = ax3.bar(x + width/2, model2_f1, width, label=model2_name, 
                color='lightcoral', edgecolor='black', linewidth=1.5)

ax3.set_xlabel('Class', fontsize=12, fontweight='bold')
ax3.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
ax3.set_title('F1-Score Comparison', fontsize=14, fontweight='bold')
ax3.set_xticks(x)
ax3.set_xticklabels(class_names, fontsize=10)
ax3.legend(fontsize=9, loc='upper right')
ax3.set_ylim([0, 1.1])
ax3.grid(True, alpha=0.3, axis='y')

# Add value labels
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        if height > 0:
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9)

# ============= Overall Accuracy Comparison =============
ax4 = axes[1, 1]
models = ['Model 1\n(Before)', 'Model 2\n(After)']
accuracies = [model1_accuracy, model2_accuracy]
colors = ['skyblue', 'lightcoral']

bars = ax4.bar(models, accuracies, color=colors, edgecolor='black', linewidth=2, width=0.5)
ax4.set_ylabel('Overall Accuracy', fontsize=12, fontweight='bold')
ax4.set_title('Overall Accuracy Comparison', fontsize=14, fontweight='bold')
ax4.set_ylim([0, 1.0])
ax4.grid(True, alpha=0.3, axis='y')

# Add value labels and percentage
for i, (bar, acc) in enumerate(zip(bars, accuracies)):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2., height + 0.02,
            f'{acc:.2%}\n({acc:.4f})', ha='center', va='bottom', 
            fontsize=11, fontweight='bold')

# Add horizontal line at 0.25 (random guess for 4 classes)
ax4.axhline(y=0.25, color='red', linestyle='--', linewidth=2, 
           label='Random Guess (25%)', alpha=0.7)
ax4.legend(fontsize=10)

# Add summary text box
summary_text = f"""
Model 1 Summary:
• Predicts only "Normal" class
• Accuracy: {model1_accuracy:.2%}
• Only 1 of 4 classes detected

Model 2 Summary:
• Predicts only "Glaucoma" class  
• Accuracy: {model2_accuracy:.2%}
• Only 1 of 4 classes detected
• WORSE than Model 1

⚠️ Both models are severely biased!
"""

fig.text(0.98, 0.02, summary_text, fontsize=10, 
         bbox={'boxstyle': 'round', 'facecolor': 'wheat', 'alpha': 0.8},
         verticalalignment='bottom', horizontalalignment='right',
         family='monospace')

plt.tight_layout(rect=[0, 0.03, 1, 0.99])

# Save the figure
output_dir = Path("evaluation_results")
output_dir.mkdir(exist_ok=True)
output_file = output_dir / "model_comparison.png"
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"✓ Comparison graph saved to: {output_file}")

plt.show()
