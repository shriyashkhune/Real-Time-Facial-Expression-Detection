
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path

# Locate project folder
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Load trained V2 model
MODEL_PATH = PROJECT_DIR / "models" / "final_expression_model_v2.keras"
model = tf.keras.models.load_model(MODEL_PATH)

# Expression classes
class_names = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise"
]

# Load face detector
face_detector = cv2.CascadeClassifier(
    cv2.data.haarcascades +
    "haarcascade_frontalface_default.xml"
)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

print("Real-Time Facial Expression Detection Started")
print("Press Q to quit.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error reading webcam.")
        break

    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:

        # Extract face
        face = gray[y:y+h, x:x+w]

        # Resize to 48x48
        face = cv2.resize(face, (48, 48))

        # Normalize
        face = face.astype("float32") / 255.0

        # Prepare model input
        face = np.expand_dims(face, axis=0)
        face = np.expand_dims(face, axis=-1)

        # Predict expression
        predictions = model.predict(face, verbose=0)

        expression_index = np.argmax(predictions)
        expression = class_names[expression_index]

        confidence = float(
            predictions[0][expression_index]
        ) * 100

        # Draw face rectangle
        cv2.rectangle(
            frame,
            (x, y),
            (x+w, y+h),
            (0, 255, 0),
            2
        )

        # Display prediction
        label = f"{expression}: {confidence:.1f}%"

        cv2.putText(
            frame,
            label,
            (x, y-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    # Show output
    cv2.imshow(
        "Real-Time Facial Expression Detection",
        frame
    )

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

print("Detection stopped.")
