"""Build dataset/train and dataset/test from github.com/muxspace/facial_expressions.

Usage: git clone https://github.com/muxspace/facial_expressions fx
       python prepare_data.py fx
"""
import csv
import hashlib
import random
import sys
from pathlib import Path

import cv2

from app.preprocess import crop_face, detect_faces

CLASSES = {"anger": "angry", "happiness": "happy", "neutral": "neutral", "sadness": "sad"}
MAX_PER_CLASS = 800
random.seed(42)

src = Path(sys.argv[1])
items = {name: [] for name in CLASSES.values()}
with open(src / "data" / "legend.csv") as f:
    for row in csv.DictReader(f):
        label = CLASSES.get(row["emotion"].lower())
        if label:
            items[label].append(src / "images" / row["image"])

seen = set()  # skips duplicate images so none lands in both train and test
for label, paths in items.items():
    random.shuffle(paths)
    faces = []
    for path in paths:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        boxes = detect_faces(gray)
        if not boxes:
            continue
        face = crop_face(gray, boxes[0])
        key = hashlib.md5(face.tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        faces.append(face)
        if len(faces) == MAX_PER_CLASS:
            break
    cut = int(len(faces) * 0.8)
    for split, group in (("train", faces[:cut]), ("test", faces[cut:])):
        out = Path("dataset") / split / label
        out.mkdir(parents=True, exist_ok=True)
        for i, face in enumerate(group):
            cv2.imwrite(str(out / f"{label}_{i:04d}.png"), face)
    print(label, "train:", cut, "test:", len(faces) - cut)
