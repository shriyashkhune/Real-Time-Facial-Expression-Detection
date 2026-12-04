
import tensorflow as tf

# Dataset paths
train_path = "dataset/fer2013/train"
test_path = "dataset/fer2013/test"

# Image settings
IMAGE_SIZE = (48, 48)
BATCH_SIZE = 64
SEED = 123
CLASS_NAMES = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Load training data and create validation split
train_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="int",
    validation_split=0.2,
    subset="training",
    seed=SEED
)

# Load validation data
val_ds = tf.keras.utils.image_dataset_from_directory(
    train_path,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="int",
    validation_split=0.2,
    subset="validation",
    seed=SEED
)

# Load testing data
test_ds = tf.keras.utils.image_dataset_from_directory(
    test_path,
    class_names=CLASS_NAMES,
    image_size=IMAGE_SIZE,
    color_mode="grayscale",
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

# Normalize pixel values between 0 and 1
def normalize_images(images, labels):
    images = tf.cast(images, tf.float32) / 255.0
    return images, labels

train_ds = train_ds.map(normalize_images)
val_ds = val_ds.map(normalize_images)
test_ds = test_ds.map(normalize_images)

# Improve data loading performance
AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)
test_ds = test_ds.prefetch(buffer_size=AUTOTUNE)

# Display dataset information
print("\nExpression classes:", train_ds.class_names if hasattr(train_ds, "class_names") else "Loaded")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)

for images, labels in train_ds.take(1):
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Minimum pixel value:", tf.reduce_min(images).numpy())
    print("Maximum pixel value:", tf.reduce_max(images).numpy())

print("\nDataset preprocessing completed successfully!")
