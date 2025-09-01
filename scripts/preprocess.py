import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical

def load_data(data_dir, img_size):
    categories = os.listdir(data_dir)
    data = []
    labels = []
    for idx, category in enumerate(categories):
        category_path = os.path.join(data_dir, category)
        for img_name in os.listdir(category_path):
            img_path = os.path.join(category_path, img_name)
            try:
                img = cv2.imread(img_path, cv2.IMREAD_COLOR)
                img = cv2.resize(img, (img_size, img_size))
                data.append(img)
                labels.append(idx)
            except Exception as e:
                print(f"Error loading image {img_path}: {e}")
    data = np.array(data) / 255.0
    labels = to_categorical(labels, num_classes=len(categories))
    return data, labels
