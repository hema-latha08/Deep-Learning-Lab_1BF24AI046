
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras import layers, models
from sklearn.metrics import classification_report

# Create output folder
os.makedirs("outputs", exist_ok=True)

# 1. Load CIFAR-10 dataset
print("Loading CIFAR-10 dataset...")

(x_train, y_train), (x_test, y_test) = (
    tf.keras.datasets.cifar10.load_data()
)

# 2. Use a very small dataset for faster training
x_train = x_train[:1000].astype("float32") / 255.0
y_train = y_train[:1000].flatten()

x_test = x_test[:200].astype("float32") / 255.0
y_test = y_test[:200].flatten()

class_names = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

print("Training images:", x_train.shape)
print("Testing images:", x_test.shape)

# 3. Display sample images
plt.figure(figsize=(8, 4))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_train[i])
    plt.title(class_names[y_train[i]])
    plt.axis("off")

plt.suptitle("CIFAR-10 Sample Images")
plt.tight_layout()
plt.savefig("outputs/cifar10_samples.png")
plt.show()

# 4. Build a small CNN model
print("\nBuilding CNN model...")

model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    layers.Conv2D(
        8, (3, 3), activation="relu"
    ),

    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dense(32, activation="relu"),

    layers.Dense(10, activation="softmax")
])

# 5. Compile the model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nCNN Model Summary:")
model.summary()

# 6. Train the model for only one epoch
print("\nStarting CNN training...")

history = model.fit(
    x_train,
    y_train,
    epochs=1,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

# 7. Evaluate the model
print("\nEvaluating model...")

loss, accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

print("\nTest Loss:", loss)
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# 8. Generate classification report
predictions = model.predict(x_test, verbose=0)

predicted_classes = np.argmax(
    predictions, axis=1
)

report = classification_report(
    y_test,
    predicted_classes,
    labels=list(range(10)),
    target_names=class_names,
    zero_division=0
)

print("\nClassification Report:")
print(report)

# 9. Save results
with open("outputs/cnn_results.txt", "w") as file:

    file.write("CIFAR-10 CNN RESULTS\n")
    file.write("====================\n")

    file.write(
        f"Training Images: {len(x_train)}\n"
    )

    file.write(
        f"Testing Images: {len(x_test)}\n"
    )

    file.write(
        f"Test Loss: {loss:.4f}\n"
    )

    file.write(
        f"Test Accuracy: {accuracy * 100:.2f}%\n\n"
    )

    file.write(report)

# 10. Plot accuracy graph
plt.figure(figsize=(6, 4))

plt.plot(
    history.history["accuracy"],
    label="Training Accuracy"
)

plt.plot(
    history.history["val_accuracy"],
    label="Validation Accuracy"
)

plt.title("CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)

plt.savefig("outputs/cnn_accuracy.png")
plt.show()

# 11. Plot loss graph
plt.figure(figsize=(6, 4))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.title("CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)

plt.savefig("outputs/cnn_loss.png")
plt.show()

# 12. Save trained model
model.save("outputs/cifar10_cnn_model.keras")

print("\nCNN training completed!")
print("All results saved in the outputs folder.")
