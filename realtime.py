import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os
import sys

print("NEW CODE RUNNING")

MODEL_PATH = "emotion_model.h5"
CASCADE_PATH = "haarcascade_frontalface_default.xml"

emotion_labels = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

if not os.path.exists(MODEL_PATH):
    print(f"Error: {MODEL_PATH} not found")
    sys.exit()

if not os.path.exists(CASCADE_PATH):
    print(f"Error: {CASCADE_PATH} not found")
    sys.exit()

print("Loading model...")
model = load_model(MODEL_PATH)

face_cascade = cv2.CascadeClassifier(CASCADE_PATH)

if face_cascade.empty():
    print("Error: Could not load haarcascade file")
    sys.exit()

cap = None

print("Searching for camera with CAP_DSHOW...")
for i in range(5):
    print(f"Checking camera index: {i}")
    temp_cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if not temp_cap.isOpened():
        temp_cap.release()
        continue

    ret, test_frame = temp_cap.read()

    if ret and test_frame is not None:
        cap = temp_cap
        print(f"Using camera index: {i}")
        break

    temp_cap.release()

if cap is None:
    print("Trying default backend...")
    for i in range(5):
        print(f"Checking camera index: {i}")
        temp_cap = cv2.VideoCapture(i)

        if not temp_cap.isOpened():
            temp_cap.release()
            continue

        ret, test_frame = temp_cap.read()

        if ret and test_frame is not None:
            cap = temp_cap
            print(f"Using camera index: {i}")
            break

        temp_cap.release()

if cap is None:
    print("No working camera found")
    sys.exit()

print("Press 'q' to quit")

while True:
    ret, frame = cap.read()

    if not ret or frame is None:
        print("Skipping empty frame")
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.3,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]

        try:
            face = cv2.resize(face, (48, 48))
        except:
            continue

        face = face.astype("float32") / 255.0
        face = np.reshape(face, (1, 48, 48, 1))

        prediction = model.predict(face, verbose=0)
        label = emotion_labels[np.argmax(prediction)]

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            label,
            (x, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

    cv2.imshow("Emotion Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
