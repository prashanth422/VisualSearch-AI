import sys
import json
import numpy as np
import tensorflow as tf

model = tf.keras.models.load_model("models/product_classifier.keras")

with open("models/class_names.json") as f:
    class_names = json.load(f)

image = tf.keras.utils.load_img(sys.argv[1], target_size=(160, 160))
image = tf.keras.utils.img_to_array(image)
image = np.expand_dims(image, axis=0)

scores = model.predict(image, verbose=0)[0]
index = int(np.argmax(scores))

print(json.dumps({
    "category": class_names[index],
    "confidence": float(scores[index]),
    "probabilities": {
        name: float(score)
        for name, score in zip(class_names, scores)
    }
}))
