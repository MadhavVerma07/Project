"""Face detection and preprocessing shared by data preparation and the app."""
import cv2
import numpy as np

SIZE = 48
CASCADE = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def detect_faces(gray):
    """Return a list of (x, y, w, h) boxes, largest first."""
    boxes = CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
    return sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)


def crop_face(gray, box):
    x, y, w, h = box
    return cv2.resize(gray[y:y + h, x:x + w], (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_model_input(face):
    return face.astype(np.float32).reshape(1, SIZE, SIZE, 1)
