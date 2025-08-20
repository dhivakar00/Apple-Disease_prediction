import os
import xml.etree.ElementTree as ET
import pandas as pd

# 📂 Your data path
ANNOT_DIR = 'data/train/annots'
IMAGE_DIR = 'data/train/images'
OUTPUT_CSV = 'dataset.csv'

records = []

for xml_file in os.listdir(ANNOT_DIR):
    if not xml_file.endswith('.xml'):
        continue

    xml_path = os.path.join(ANNOT_DIR, xml_file)
    tree = ET.parse(xml_path)
    root = tree.getroot()

    # 🧠 Grab image filename (optional sanity check)
    filename = root.find('filename').text.strip()

    # 🩺 Get label from <object><name> (first label only if multiple)
    object_tag = root.find('object')
    if object_tag is not None:
        label = object_tag.find('name').text.strip()
    else:
        label = "Unknown"  # If no label found

    records.append({'filename': filename, 'label': label})

# 📝 Save to CSV
df = pd.DataFrame(records)
df.to_csv(OUTPUT_CSV, index=False)
print(f"✅ CSV saved to {OUTPUT_CSV}")
