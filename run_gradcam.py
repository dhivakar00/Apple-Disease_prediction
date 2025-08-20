import os
import cv2
import numpy as np
import tensorflow as tf
from gradcam_utils import make_gradcam_heatmap
import random
# ==== CONFIGURATION ====
MODEL_PATH = "model.h5"
IMG_DIR = "data/valid/images"
MASK_DIR = "data/valid/masks"
OUTPUT_DIR = "results"
LAST_CONV_LAYER = "conv5_block3_out"
IMG_SIZE = (224, 224)

# ==== SETUP ====
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("[INFO] Loading model...")
model = tf.keras.models.load_model(MODEL_PATH)

# ==== UTILITIES ====
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, IMG_SIZE)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_array = np.expand_dims(img_rgb / 255.0, axis=0)
    return img, img_array

def load_mask(mask_path):
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    mask = cv2.resize(mask, IMG_SIZE)
    _, mask_bin = cv2.threshold(mask, 127, 1, cv2.THRESH_BINARY)
    return mask_bin

def compute_iou(mask1, mask2):
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return intersection / union if union != 0 else 0.0

# ==== PROCESSING LOOP ====
iou_results = []

# Limit to first 20 images only
image_filenames = random.sample(os.listdir(IMG_DIR), 20)

for filename in image_filenames:
    print(f"[INFO] Processing {filename}")
    
    img_path = os.path.join(IMG_DIR, filename)
    filename_no_ext = os.path.splitext(filename)[0]  # e.g., '241'
    mask_filename = f"{filename_no_ext}_mask.png"
    mask_path = os.path.join(MASK_DIR, mask_filename)

    if not os.path.exists(mask_path):
        print(f"[WARNING] No mask found for {filename}, skipping.")
        continue

    original_img, img_array = preprocess_image(img_path)
    heatmap = make_gradcam_heatmap(img_array, model, LAST_CONV_LAYER)

    # Resize heatmap to match mask size
    heatmap_resized = cv2.resize(heatmap, IMG_SIZE)
    heatmap_bin = np.where(heatmap_resized > 0.5, 1, 0)

    # Load mask and compute IoU
    mask_bin = load_mask(mask_path)
    iou = compute_iou(heatmap_bin, mask_bin)
    iou_results.append((filename_no_ext, iou))

    # Save overlay
    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(original_img, 0.6, heatmap_color, 0.4, 0)
    output_path = os.path.join(OUTPUT_DIR, f"{filename_no_ext}_gradcam.png")
    cv2.imwrite(output_path, overlay)

# ==== GENERATE REPORT ====
report_path = os.path.join(OUTPUT_DIR, "iou_report.txt")
with open(report_path, "w") as f:
    total_iou = 0
    for img_name, iou in iou_results:
        f.write(f"{img_name}: IoU = {iou:.4f}\n")
        total_iou += iou
    avg_iou = total_iou / len(iou_results) if iou_results else 0
    f.write(f"\nAverage IoU: {avg_iou:.4f}\n")

print(f"[✅] Done! Grad-CAMs and IoU report saved in '{OUTPUT_DIR}'")
