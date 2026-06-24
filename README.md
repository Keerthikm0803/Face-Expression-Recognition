# Face Expression Recognition

## Overview
This project uses Deep Learning and Computer Vision techniques to detect human faces and recognize facial expressions in real time.

## Features
- Face Detection
- Emotion Recognition
- Real-time Webcam Support
- User-friendly Interface using Streamlit
- Supports multiple emotions:
  - Happy 😀
  - Sad 😢
  - Angry 😠
  - Surprise 😲
  - Neutral 😐

## Technologies Used
- Python
- OpenCV
- PyTorch
- FaceNet
- Transformers
- Streamlit
- NumPy
- Pillow

## Project Workflow
1. Capture image/video from webcam.
2. Detect faces using MTCNN.
3. Extract facial features using FaceNet.
4. Classify emotions using a trained model.
5. Display the predicted expression.

## Installation

Clone the repository:

```bash
git clone https://github.com/Keerthikm0803/Face-Expression-Recognition.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Output
(Add screenshots here)

## Future Improvements
- Higher accuracy models
- Multi-face emotion detection
- Emotion analytics dashboard
- Mobile deployment

## Author
Keerthi KM
