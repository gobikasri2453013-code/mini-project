import tensorflow as tf
import numpy as np
import cv2
import os

IMG_SIZE = 224

# Load trained model
model = tf.keras.models.load_model("model/resnet50_model.keras")

# Dataset path (same folder used for training)
DATASET_PATH = r"C:\Users\Gobikasri D\OneDrive\Desktop\project\muliclass"

# Get class names automatically
class_names = sorted(os.listdir(DATASET_PATH))

print("Classes:", class_names)

def predict_image(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    predicted_index = np.argmax(prediction)
    predicted_class = class_names[predicted_index]
    confidence = np.max(prediction) * 100

    print("\nPredicted Leaf Type:", predicted_class)
    print("Confidence: {:.2f}%".format(confidence))


# 🔹 Give test image path here
test_image = "test_leaf.jpg"

predict_image(test_image)