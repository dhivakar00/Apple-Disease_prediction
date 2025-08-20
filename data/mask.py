import os
import cv2
import numpy as np
import xml.etree.ElementTree as ET
from tqdm import tqdm

# 🗂️ Set your paths
DATASET_ROOT = '/home/harishankar/Downloads/Apple_Diseases/Data'
SUBSETS = ['train', 'valid']  # use 'valid' or 'test' depending on what you have

IMG_WIDTH = 224
IMG_HEIGHT = 224

for subset in SUBSETS:
    print(f"Processing {subset}...")

    image_dir = os.path.join(DATASET_ROOT, subset, 'images')
    annot_dir = os.path.join(DATASET_ROOT, subset, 'annots')
    mask_dir = os.path.join(DATASET_ROOT, subset, 'masks')
    os.makedirs(mask_dir, exist_ok=True)

    for image_file in tqdm(os.listdir(image_dir)):
        if not image_file.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        filename_wo_ext = os.path.splitext(image_file)[0]
        img_path = os.path.join(image_dir, image_file)
        xml_path = os.path.join(annot_dir, f"{filename_wo_ext}.xml")
        mask_path = os.path.join(mask_dir, f"{filename_wo_ext}_mask.png")

        if not os.path.exists(xml_path):
            print(f"Skipping {image_file} — XML not found!")
            continue

        # Read the image to get size
        image = cv2.imread(img_path)
        if image is None:
            print(f"Could not read image: {image_file}")
            continue

        height, width = image.shape[:2]
        mask = np.zeros((height, width), dtype=np.uint8)

        # Parse XML annotation
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.findall('object'):
            bndbox = obj.find('bndbox')
            if bndbox is not None:
                xmin = int(float(bndbox.find('xmin').text))
                ymin = int(float(bndbox.find('ymin').text))
                xmax = int(float(bndbox.find('xmax').text))
                ymax = int(float(bndbox.find('ymax').text))
                cv2.rectangle(mask, (xmin, ymin), (xmax, ymax), 1, -1)  # draw filled rectangle

        # Resize mask if needed
        mask_resized = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(mask_path, mask_resized * 255)
