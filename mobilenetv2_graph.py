import matplotlib.pyplot as plt

# 🔴 Enter MobileNetV2 validation accuracy per epoch manually
mobile_val_acc = [0.70, 0.78, 0.83, 0.86, 0.88, 0.89, 0.895, 0.897, 0.898, 0.8975]

epochs = range(1, len(mobile_val_acc) + 1)

plt.plot(epochs, mobile_val_acc)
plt.title("MobileNetV2 Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()