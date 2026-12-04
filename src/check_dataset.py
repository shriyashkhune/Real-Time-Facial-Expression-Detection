
import os

dataset_path = "dataset/fer2013"

train_path = os.path.join(dataset_path, "train")
test_path = os.path.join(dataset_path, "test")

classes = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

print("DATASET INSPECTION")
print("------------------")

for emotion in classes:

    train_folder = os.path.join(train_path, emotion)
    test_folder = os.path.join(test_path, emotion)

    train_count = len(os.listdir(train_folder))
    test_count = len(os.listdir(test_folder))

    print(f"{emotion}:")
    print(f"  Training images: {train_count}")
    print(f"  Testing images: {test_count}")

print("\nDataset inspection completed!")
