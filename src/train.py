import numpy as np
import tensorflow as tf
from pathlib import Path

from load_dataset import train_ds, val_ds, test_ds
from model import build_model

print("\n========== CNN TRAINING ==========")

# Verify expression classes
expected_classes = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

actual_classes = sorted(
    folder.name
    for folder in Path("dataset/fer2013/train").iterdir()
    if folder.is_dir()
)

print("Expression classes:", actual_classes)

if actual_classes != expected_classes:
    raise ValueError("Expression class order is incorrect!")
# Calculate class weights to handle imbalanced data
train_path = Path("dataset/fer2013/train")

class_counts = {
    class_name: sum(
        1 for file in (train_path / class_name).iterdir()
        if file.is_file()
    )
    for class_name in expected_classes
}

total_images = sum(class_counts.values())
num_classes = len(expected_classes)

class_weights = {
    index: min(
        total_images / (num_classes * class_counts[class_name]),
        4.0
    )
    for index, class_name in enumerate(expected_classes)
}
print("\nClass Weights:")
for class_name, weight in zip(expected_classes, class_weights.values()):
    print(f"{class_name}: {weight:.2f}")

# Create CNN model
model = build_model()

print("\nCNN model created!")
model.summary()

# Create models directory
Path("models").mkdir(exist_ok=True)

# Training callbacks
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        "models/best_expression_model_v3.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )
]

# Initial training run
EPOCHS = 20

print("\nStarting CNN training...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks,
    class_weight=class_weights
)

# Evaluate model
print("\n========== MODEL EVALUATION ==========")

test_loss, test_accuracy = model.evaluate(test_ds)

print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")

# Save final model
model.save("models/final_expression_model_v3.keras")

print("\nCNN TRAINING COMPLETED SUCCESSFULLY!")
