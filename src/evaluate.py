
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
import seaborn as sns

from load_dataset import test_ds

# Load trained model
model = tf.keras.models.load_model("models/final_expression_model_v2.keras")

# Class names
class_names = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "neutral",
    "sad",
    "surprise"
]

# Collect actual and predicted labels
y_true = []
y_pred = []

for images, labels in test_ds:

    predictions = model.predict(images, verbose=0)

    predicted_labels = np.argmax(predictions, axis=1)

    y_true.extend(labels.numpy())
    y_pred.extend(predicted_labels)

# Classification report
print("\nCLASSIFICATION REPORT\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=class_names,
    zero_division=0
))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.savefig("models/confusion_matrix.png")

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Predicted Expression")
plt.ylabel("Actual Expression")
plt.title("FER-2013 Confusion Matrix")

plt.tight_layout()

plt.savefig("models/confusion_matrix.png")

plt.show()

print("\nEvaluation completed successfully!")
