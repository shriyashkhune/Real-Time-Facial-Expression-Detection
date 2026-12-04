
import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
from PIL import Image

# Page configuration
st.set_page_config(
    page_title="Facial Expression Detection",
    page_icon="😊",
    layout="wide"
)

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "final_expression_model_v2.keras"

EXPRESSIONS = [
    "Angry", "Disgust", "Fear", "Happy",
    "Neutral", "Sad", "Surprise"
]

# Load trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

model = load_model()

# Load face detector
@st.cache_resource
def load_face_detector():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)

    if detector.empty():
        raise RuntimeError("Could not load face detector.")

    return detector

face_detector = load_face_detector()

# Analyze uploaded image
def analyze_image(image):
    image_array = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)

    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    results = []
    annotated = image_array.copy()

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face.astype("float32") / 255.0
        face = np.expand_dims(face, axis=(0, -1))

        predictions = model.predict(face, verbose=0)[0]
        predicted_index = int(np.argmax(predictions))

        expression = EXPRESSIONS[predicted_index]
        confidence = float(predictions[predicted_index]) * 100

        results.append({
            "expression": expression,
            "confidence": confidence,
            "scores": predictions * 100
        })

        cv2.rectangle(
            annotated, (x, y), (x+w, y+h), (0, 255, 0), 2
        )

        cv2.putText(
            annotated,
            f"{expression}: {confidence:.1f}%",
            (x, max(y-10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    return annotated, results


# Dashboard
st.title("😊 Real-Time Facial Expression Detection")
st.write(
    "CNN-based system trained on the FER-2013 dataset "
    "to estimate visible facial expressions."
)

st.divider()

tab1, tab2 = st.tabs(["📷 Webcam Capture", "🖼️ Upload Image"])

# Webcam tab
with tab1:
    st.subheader("Capture a Photo")

    camera_image = st.camera_input("Take a picture")

    if camera_image is not None:
        image = Image.open(camera_image)
        annotated, results = analyze_image(image)

        st.image(annotated, caption="Analyzed Image")

        if results:
            for result in results:
                st.success(
                    f"Expression: {result['expression']} | "
                    f"Confidence: {result['confidence']:.2f}%"
                )
                st.bar_chart({
                    EXPRESSIONS[i]: float(result["scores"][i])
                    for i in range(7)
                })
        else:
            st.warning("No face detected. Try another photo.")

# Upload tab
with tab2:
    st.subheader("Upload a Face Image")

    uploaded_file = st.file_uploader(
        "Choose an image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        annotated, results = analyze_image(image)

        st.image(annotated, caption="Analyzed Image")

        if results:
            for result in results:
                st.success(
                    f"Expression: {result['expression']} | "
                    f"Confidence: {result['confidence']:.2f}%"
                )
                st.bar_chart({
                    EXPRESSIONS[i]: float(result["scores"][i])
                    for i in range(7)
                })
        else:
            st.warning("No face detected. Try another image.")

st.divider()

st.caption(
    "Predictions estimate visible facial expressions; "
    "they do not determine a person's actual emotional state."
)
