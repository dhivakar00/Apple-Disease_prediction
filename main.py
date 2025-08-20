from data_loader import load_data
from model import build_model
import tensorflow as tf

# Constants
CSV_PATH = "data/train/dataset.csv"
IMAGE_DIR = "data/train/images"
MODEL_SAVE_PATH = "model.h5"
EPOCHS = 10
BATCH_SIZE = 16

# Load dataset
X_train, X_test, y_train, y_test, label_encoder = load_data(CSV_PATH, IMAGE_DIR)

# Build the model
model = build_model(input_shape=(224, 224, 3), num_classes=y_train.shape[1])

# Train the model
history = model.fit(X_train, y_train,
                    validation_data=(X_test, y_test),
                    epochs=EPOCHS,
                    batch_size=BATCH_SIZE)

# Save the model
model.save(MODEL_SAVE_PATH)
print(f"✅ Model saved to {MODEL_SAVE_PATH}")
