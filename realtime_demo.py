# realtime_demo.py
import cv2
import numpy as np
import json
import os
from tensorflow.keras.models import load_model

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model.h5")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
IMG_SIZE = (48,48)

# Load model and label map
model = load_model(MODEL_PATH)
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)  # index -> label

# In case label_map keys are strings (json), convert to int-keyed dict
label_map = {int(k): v for k, v in label_map.items()}
# Build array where index -> label
num_classes = len(label_map)
labels = [label_map[i] for i in range(num_classes)]

# Face detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap = cv2.VideoCapture(0)  # 0 is default webcam

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions or device index.")

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        # Expand box slightly for better capture (optional)
        pad = 10
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(frame.shape[1], x + w + pad)
        y2 = min(frame.shape[0], y + h + pad)

        face = gray_frame[y1:y2, x1:x2]
        try:
            face = cv2.resize(face, IMG_SIZE)
        except Exception as e:
            continue

        face = face.astype("float") / 255.0
        face = np.expand_dims(face, axis=0)   # batch dim
        face = np.expand_dims(face, axis=-1)  # channels

        preds = model.predict(face)
        class_id = np.argmax(preds)
        confidence = float(np.max(preds))

        label = labels[class_id]
        label_text = f"{label} ({confidence*100:.1f}%)"

        # Draw box and label
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(frame, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (36,255,12), 2)

    cv2.imshow("Facial Emotion Recognition", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
