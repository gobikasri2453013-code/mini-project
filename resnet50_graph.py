import matplotlib.pyplot as plt

# 🔴 Enter ResNet50 validation accuracy per epoch manually
resnet_val_acc = [0.75, 0.82, 0.87, 0.90, 0.92, 0.93, 0.931, 0.932, 0.9325, 0.9320]

epochs = range(1, len(resnet_val_acc) + 1)

plt.plot(epochs, resnet_val_acc)
plt.title("ResNet50 Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0,1)
plt.show()