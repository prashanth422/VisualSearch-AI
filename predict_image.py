import sys
import json
import numpy as np
import tensorflow as tf
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: python predict_image.py path_to_image")
    sys.exit(1)

model = tf.keras.models.load_model("models/product_classifier.keras")

with open("models/class_names.json") as f:
    class_names = json.load(f)

image = tf.keras.utils.load_img(sys.argv[1], target_size=(160, 160))
image = tf.keras.utils.img_to_array(image)
image = np.expand_dims(image, axis=0)

predictions = model.predict(image, verbose=0)[0]
index = int(np.argmax(predictions))

print("\n--- VisualSearch AI ---")
print("Predicted category:", class_names[index])
print("Confidence:", f"{predictions[index] * 100:.2f}%")

for name, score in zip(class_names, predictions):
    print(f"{name}: {score * 100:.2f}%")
