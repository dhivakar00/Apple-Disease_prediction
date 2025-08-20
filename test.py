from data_loader import get_dataset

# --- Update your actual paths here ---
csv_path = "Data/train/train_labels.csv"
image_dir = "Data/train/images"

# Load the dataset
dataset, label_map = get_dataset(
    csv_path=csv_path,
    image_dir=image_dir,
    img_size=(224, 224),
    batch_size=16
)

# Sanity check: print some sample shapes
for images, labels in dataset.take(1):
    print("[✅] Image batch shape:", images.shape)   # should be (16, 224, 224, 3)
    print("[✅] Label batch shape:", labels.shape)   # should be (16, num_classes)

    # Optional: show first image
    import matplotlib.pyplot as plt
    plt.imshow(images[0])
    plt.title("Sample Image")
    plt.show()
    break
