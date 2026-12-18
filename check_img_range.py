import numpy as np
from PIL import Image
import os
from pathlib import Path

dataset_dir = Path("training_v2/datasets/retinal_4class")
classes = ["AMD", "Diabetic_Retinopathy", "Glaucoma", "Normal"]

for cls in classes:
    class_path = dataset_dir / cls
    if class_path.exists():
        images = os.listdir(class_path)
        if images:
            img_path = class_path / images[0]
            img = Image.open(img_path)
            img_array = np.array(img)
            print(f"Class: {cls}")
            print(f"  Image: {images[0]}")
            print(f"  Shape: {img_array.shape}")
            print(f"  Min: {img_array.min()}")
            print(f"  Max: {img_array.max()}")
            print(f"  Dtype: {img_array.dtype}")
            print("-" * 20)
            break
