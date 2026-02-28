import matplotlib.pyplot as plt

plt.figure(figsize=(12,5))

# Accuracy Graph
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Train vs Validation Accuracy")
plt.xlabel("")   # No label
plt.xticks([])   # Remove epoch numbers
plt.ylabel("Accuracy")
plt.legend(['Train','Validation'])

# Loss Graph
plt.subplot(1,2,2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Train vs Validation Loss")
plt.xlabel("")   # No label
plt.xticks([])   # Remove epoch numbers
plt.ylabel("Loss")
plt.legend(['Train','Validation'])

plt.tight_layout()
plt.show()