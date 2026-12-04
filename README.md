# 😊 Real-Time Facial Expression Detection

## 📌 Project Overview

Real-Time Facial Expression Detection is an AI/ML project that uses a Convolutional Neural Network (CNN) to identify visible facial expression categories from facial images.

The model is trained using the FER-2013 dataset and integrated with a Streamlit web application.

## 🎯 Objectives

- Detect faces in images using OpenCV.
- Predict one of seven visible facial expression categories.
- Display prediction confidence scores.
- Provide an interactive web interface using Streamlit.
- Explore deep learning and computer vision applications.

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Computer Vision:** OpenCV
- **Data Processing:** NumPy
- **Visualization:** Streamlit
- **Dataset:** FER-2013

## 😀 Supported Expression Categories

The model predicts seven expression categories:

1. Angry
2. Disgust
3. Fear
4. Happy
5. Neutral
6. Sad
7. Surprise

## ✨ Key Features

- Face detection using Haar Cascade.
- CNN-based facial expression classification.
- Image upload and prediction.
- Webcam photo capture and prediction.
- Confidence percentage for predictions.
- Expression score visualization.
- Interactive Streamlit dashboard.

## 🧠 Model Architecture

The project uses a Convolutional Neural Network (CNN).

Architecture:

```text
Input Image (48 × 48 × 1)
          |
     Conv2D (32)
          |
 Batch Normalization
          |
      MaxPooling
          |
     Conv2D (64)
          |
 Batch Normalization
          |
      MaxPooling
          |
    Conv2D (128)
          |
 Batch Normalization
          |
      MaxPooling
          |
       Flatten
          |
    Dense (128)
          |
      Dropout
          |
    Dense (7)
          |
   Softmax Output
          |
 Expression Prediction
```

## 📂 Project Structure

```text
Real-Time-Facial-Expression-Detection/
│
├── dataset/
│   └── fer2013/
│
├── models/
│   └── final_expression_model_v2.keras
│
├── src/
│   ├── check_dataset.py
│   ├── load_dataset.py
│   ├── preprocess.py
│   ├── model.py
│   ├── train.py
│   ├── evaluate.py
│   └── realtime_detection.py
│
├── app.py
├── test_camera.py
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/shriyashkhune/Real-Time-Facial-Expression-Detection.git
```

### 2. Open the project folder

```bash
cd Real-Time-Facial-Expression-Detection
```

### 3. Create a virtual environment

```bash
python -m venv tfenv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\tfenv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install tensorflow==2.21.0 opencv-python==4.11.0.86 numpy matplotlib seaborn scikit-learn pillow streamlit
```

### 6. Run the Streamlit application

```bash
python -m streamlit run app.py
```

## 📊 Model Information

- Dataset: FER-2013
- Input image size: 48 × 48 pixels
- Image format: Grayscale
- Number of classes: 7
- Model type: CNN
- Test accuracy of the V2 model: Approximately 49.37%

## 🚀 Future Improvements

- Improve classification accuracy.
- Address class imbalance.
- Experiment with deeper CNN architectures.
- Implement continuous real-time webcam detection in the web application.
- Deploy the application online.

## ⚠️ Disclaimer

This system estimates visible facial expression categories from images. It does not determine a person's actual emotional state or feelings.

## 👨‍💻 Author

**Shriyash Khune**

AIML Engineering Student

GitHub: https://github.com/shriyashkhune

---

⭐ If you find this project interesting, feel free to explore the repository!
