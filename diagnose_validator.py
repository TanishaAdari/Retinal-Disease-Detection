
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
import numpy as np
from PIL import Image
from pathlib import Path

def test_preprocessing():
    model_path = Path("training_v2/models/retinal_classifier_v2.h5")
    model = keras.models.load_model(model_path, compile=False)
    img_size = 224

    # Get a sample image
    retinal_dir = Path("training_v2/datasets/retinal/ODIR-5K/ODIR-5K/Training Images")
    img_path = list(retinal_dir.glob("*.jpg"))[0]
    img = Image.open(img_path).convert('RGB').resize((img_size, img_size))
    img_array = np.array(img, dtype=np.float32)

    print(f"\n--- Testing Preprocessing on {img_path.name} ---")
    
    # 1. Rescaled [0, 1]
    pred_rescaled = model.predict(np.expand_dims(img_array/255.0, 0), verbose=0)[0][0]
    print(f"Rescaled [0, 1]: {pred_rescaled:.8f}")
    
    # 2. Raw [0, 255]
    pred_raw = model.predict(np.expand_dims(img_array, 0), verbose=0)[0][0]
    print(f"Raw [0, 255]:      {pred_raw:.8f}")
    
    # 3. Random noise [0, 1]
    rand_01 = np.random.rand(1, img_size, img_size, 3)
    pred_rand01 = model.predict(rand_01, verbose=0)[0][0]
    print(f"Random [0, 1]:     {pred_rand01:.8f}")
    
    # 4. Random noise [0, 255]
    rand_255 = np.random.rand(1, img_size, img_size, 3) * 255.0
    pred_rand255 = model.predict(rand_255, verbose=0)[0][0]
    print(f"Random [0, 255]:   {pred_rand255:.8f}")

test_preprocessing()
