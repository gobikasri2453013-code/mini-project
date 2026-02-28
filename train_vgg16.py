import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import VGG16
from tensorflow.keras import layers, models
import os
import matplotlib.pyplot as plt
import json

IMG_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 10

DATASET_PATH = r"C:\Users\Gobikasri D\OneDrive\Desktop\project\muliclass"

datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

train_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    DATASET_PATH,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)

base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224,224,3))
base_model.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation='relu'),
    layers.Dense(train_data.num_classes, activation='softmax')
])

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

print("Training VGG16...")
history = model.fit(train_data, validation_data=val_data, epochs=EPOCHS)

loss, accuracy = model.evaluate(val_data)
print("VGG16 Accuracy:", accuracy*100)

os.makedirs("model", exist_ok=True)
model.save("model/vgg16_model.keras")

# Save accuracy history
with open("model/vgg16_history.json", "w") as f:
    json.dump(history.history, f)

print("VGG16 Model Saved")