import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("models/product_classifier.keras")

ds = tf.keras.utils.image_dataset_from_directory(
    "dataset/validation",
    image_size=(160, 160),
    batch_size=16,
    shuffle=False,
    label_mode="int"
)

y_true = np.concatenate([y.numpy() for x, y in ds])
predictions = model.predict(ds)
y_pred = np.argmax(predictions, axis=1)

classes = ds.class_names

matrix = tf.math.confusion_matrix(
    y_true, y_pred, num_classes=len(classes)
).numpy()

print("\nClasses:", classes)
print("\nConfusion Matrix:")
print(matrix)

for i, name in enumerate(classes):
    total = matrix[i].sum()
    correct = matrix[i, i]
    print(f"{name}: {correct}/{total} correct ({correct/total*100:.2f}%)")

print("\nOverall accuracy:", f"{np.trace(matrix)/matrix.sum()*100:.2f}%")