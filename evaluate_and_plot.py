# evaluate_and_plot.py
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns   # seaborn optional - if not installed remove sns usage

MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model.h5")
LABEL_MAP_PATH = os.path.join(MODEL_DIR, "label_map.json")
VAL_DIR = os.path.join("dataset", "val")
IMG_SIZE = (48,48)
BATCH_SIZE = 64

model = load_model(MODEL_PATH)
with open(LABEL_MAP_PATH, "r") as f:
    label_map = json.load(f)
# label_map: index -> label (because we saved reversed earlier)
# Build index->label list sorted by index
num_classes = len(label_map)
labels = [label_map[str(i)] if isinstance(list(label_map.keys())[0], str) else label_map[i] for i in range(num_classes)]

# Prepare validation generator
val_datagen = ImageDataGenerator(rescale=1.0/255.0)
val_generator = val_datagen.flow_from_directory(
    VAL_DIR,
    target_size=IMG_SIZE,
    color_mode='grayscale',
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

# Predictions
val_steps = int(np.ceil(val_generator.samples / BATCH_SIZE))
preds = model.predict(val_generator, steps=val_steps)
y_pred = np.argmax(preds, axis=1)
y_true = val_generator.classes

# Classification report
print("Classification Report:")
print(classification_report(y_true, y_pred, target_names=list(val_generator.class_indices.keys())))

# Confusion matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
try:
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=list(val_generator.class_indices.keys()),
                yticklabels=list(val_generator.class_indices.keys()))
    plt.title("Confusion Matrix")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.show()
except Exception as e:
    print("If seaborn isn't installed, print raw confusion matrix instead.")
    print(cm)

# Overall accuracy
acc = np.sum(y_pred == y_true) / len(y_true)
print(f"Validation accuracy: {acc*100:.2f}%")
