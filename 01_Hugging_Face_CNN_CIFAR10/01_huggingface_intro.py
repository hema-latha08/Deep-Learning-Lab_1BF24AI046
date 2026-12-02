
import os
import matplotlib.pyplot as plt

from datasets import load_dataset
from huggingface_hub import model_info, hf_hub_download

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

print("=" * 50)
print("       HUGGING FACE HUB EXPLORATION")
print("=" * 50)

# 1. Load CIFAR-10 dataset from Hugging Face
print("\nLoading CIFAR-10 dataset...")

dataset = load_dataset("uoft-cs/cifar10")

print("\nDataset loaded successfully!")
print(dataset)

# 2. Display dataset information
train_data = dataset["train"]
test_data = dataset["test"]

print("\n===== DATASET INFORMATION =====")
print("Training samples:", len(train_data))
print("Testing samples:", len(test_data))
print("Dataset features:", train_data.features)

# 3. Display image information
sample = train_data[0]

print("\n===== SAMPLE INFORMATION =====")
print("Image size:", sample["img"].size)
print("Image label:", sample["label"])

# Get class names
class_names = train_data.features["label"].names

print("Class names:", class_names)

# 4. Display and save 10 sample images
plt.figure(figsize=(12, 6))

for i in range(10):
    sample = train_data[i]

    plt.subplot(2, 5, i + 1)
    plt.imshow(sample["img"])
    plt.title(class_names[sample["label"]])
    plt.axis("off")

plt.suptitle("Hugging Face CIFAR-10 Sample Images")
plt.tight_layout()

plt.savefig(
    "outputs/huggingface_cifar10_samples.png",
    dpi=150
)

plt.show()

print("\nSample images saved successfully!")

# 5. Explore a pretrained model
model_name = "google/vit-base-patch16-224"

print("\n===== PRETRAINED MODEL INFORMATION =====")

info = model_info(model_name)

print("Model ID:", info.id)
print("Pipeline:", info.pipeline_tag)
print("Downloads:", info.downloads)
print("Likes:", info.likes)

# 6. Download model card
print("\n===== MODEL CARD =====")

try:
    readme_path = hf_hub_download(
        repo_id=model_name,
        filename="README.md"
    )

    with open(readme_path, "r", encoding="utf-8") as file:
        model_card = file.read()

    print(model_card[:2000])

    with open(
        "outputs/huggingface_model_card.txt",
        "w",
        encoding="utf-8"
    ) as file:
        file.write(model_card)

    print("\nModel card saved successfully!")

except Exception as e:
    print("Could not download model card:", e)

# 7. Save all dataset and model results
with open(
    "outputs/huggingface_results.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("HUGGING FACE HUB RESULTS\n")
    file.write("=" * 40 + "\n")

    file.write(f"Training samples: {len(train_data)}\n")
    file.write(f"Testing samples: {len(test_data)}\n")
    file.write(f"Image size: {sample['img'].size}\n")
    file.write(f"Image label: {sample['label']}\n")
    file.write(f"Class names: {class_names}\n")

    file.write(f"\nModel ID: {info.id}\n")
    file.write(f"Pipeline: {info.pipeline_tag}\n")
    file.write(f"Downloads: {info.downloads}\n")
    file.write(f"Likes: {info.likes}\n")

print("\nResults saved successfully!")
print("PROGRAM 1 COMPLETED!")
