import pandas as pd
import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(csv_path, image_dir, target_size=(224, 224), test_size=0.2):
    df = pd.read_csv(csv_path)
    image_data = []
    labels = []

    for i, row in df.iterrows():
        img_path = os.path.join(image_dir, row['filename'])
        img = cv2.imread(img_path)
        if img is not None:
            img = cv2.resize(img, target_size)
            img = img.astype("float32") / 255.0
            image_data.append(img)
            labels.append(row['label'])

    image_data = np.array(image_data)
    label_encoder = LabelEncoder()
    integer_labels = label_encoder.fit_transform(labels)
    one_hot_labels = to_categorical(integer_labels)

    X_train, X_test, y_train, y_test = train_test_split(image_data, one_hot_labels, test_size=test_size, random_state=42)

    print("[INFO] Loaded", len(df), "samples from CSV")
    print("[INFO] Classes:", dict(zip(label_encoder.classes_, range(len(label_encoder.classes_)))))

    return X_train, X_test, y_train, y_test, label_encoder
