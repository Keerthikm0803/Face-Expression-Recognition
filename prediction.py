import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

model = load_model("best_facial_expression_model.h5")

labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

def preprocess_image(image_path):
    if not os.path.exists(image_path):
        print("\nERROR: Image not found at path:", image_path)
        exit()

    img = cv2.imread(image_path)

    if img is None:
        print("\nERROR: Unable to read image. Check file path or file integrity.")
        exit()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (48, 48))
    normalized = resized / 255.0
    reshaped = np.reshape(normalized, (1, 48, 48, 1))
    return img, reshaped

def predict_expression(image_path):
    original_img, processed_img = preprocess_image(image_path)
    probabilities = model.predict(processed_img)[0]

    print("\n--- Confidence Scores for All 7 Expressions ---")
    for label, prob in zip(labels, probabilities):
        print(f"{label:10} : {prob*100:.2f}%")

    max_index = np.argmax(probabilities)
    final_expression = labels[max_index]
    final_confidence = probabilities[max_index] * 100

    print("\n==============================")
    print(f"Predicted Expression : {final_expression}")
    print(f"Confidence           : {final_confidence:.2f}%")
    print("==============================")

if __name__ == "__main__":
    image_path = input("Enter full image path: ")
    predict_expression(image_path)
