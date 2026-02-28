import matplotlib.pyplot as plt

# Enter your final accuracies here
vgg_acc = 91.45
resnet_acc = 93.20
mobile_acc = 89.75

models = ['VGG16', 'ResNet50', 'MobileNetV2']
accuracies = [vgg_acc, resnet_acc, mobile_acc]

plt.figure(figsize=(8,5))
plt.bar(models, accuracies)

plt.xlabel("Models")
plt.ylabel("Accuracy (%)")
plt.title("Final Model Accuracy Comparison")

for i in range(len(models)):
    plt.text(i, accuracies[i], f"{accuracies[i]}%", ha='center', va='bottom')

plt.ylim(0,100)
plt.show()