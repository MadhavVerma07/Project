"""Train a small CNN on dataset/ and save app/emotion_model.keras."""
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import layers, models

tf.keras.utils.set_random_seed(42)


def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        f"dataset/{split}", color_mode="grayscale", image_size=(48, 48),
        batch_size=32, shuffle=shuffle, seed=42)


train, test = load("train", True), load("test", False)
names = train.class_names  # ['angry', 'happy', 'neutral', 'sad']
y_train = np.concatenate([y.numpy() for _, y in train])
weights = compute_class_weight("balanced", classes=np.arange(len(names)), y=y_train)
weights = np.sqrt(weights)  # softened, so rare classes do not dominate

model = models.Sequential([
    layers.Input((48, 48, 1)),
    layers.Rescaling(1 / 255),
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.05),
    layers.RandomTranslation(0.05, 0.05),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dropout(0.4),
    layers.Dense(128, activation="relu"),
    layers.Dense(len(names), activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, epochs=35, class_weight=dict(enumerate(weights)), verbose=2)

y_true = np.concatenate([y.numpy() for _, y in test])
y_pred = model.predict(test, verbose=0).argmax(axis=1)
report = classification_report(y_true, y_pred, target_names=names, digits=3)
matrix = confusion_matrix(y_true, y_pred)
print(report, matrix, sep="\n")
with open("results.txt", "w") as f:
    f.write(f"{report}\nConfusion matrix (rows=true, columns=predicted), order {names}\n{matrix}\n")
model.save("app/emotion_model.keras")
