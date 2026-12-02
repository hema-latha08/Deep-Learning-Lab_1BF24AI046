
import os
import numpy as np
import matplotlib.pyplot as plt

# Create output folder
os.makedirs("outputs", exist_ok=True)

print("=" * 45)
print("       MAX POOLING USING NUMPY")
print("=" * 45)

# 1. Input feature map
image = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 8, 3, 4],
    [2, 1, 5, 6]
])

# 2. Max pooling function
def max_pooling(image, pool_size=2, stride=2):

    h, w = image.shape

    out_h = (h - pool_size) // stride + 1
    out_w = (w - pool_size) // stride + 1

    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):

            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output

# 3. Experiment 1: 2x2 pool, stride 2
result1 = max_pooling(
    image, pool_size=2, stride=2
)

# 4. Experiment 2: 2x2 pool, stride 1
result2 = max_pooling(
    image, pool_size=2, stride=1
)

# 5. Experiment 3: 3x3 pool, stride 1
result3 = max_pooling(
    image, pool_size=3, stride=1
)

# 6. Display results
print("\nOriginal Feature Map:\n", image)

print("\nMax Pooling 2x2, Stride 2:\n", result1)

print("\nMax Pooling 2x2, Stride 1:\n", result2)

print("\nMax Pooling 3x3, Stride 1:\n", result3)

# 7. Save numerical results
with open(
    "outputs/maxpooling_results.txt",
    "w"
) as file:

    file.write("MAX POOLING RESULTS\n")

    file.write("\nOriginal Feature Map:\n")
    file.write(str(image))

    file.write("\n\n2x2 Pooling, Stride 2:\n")
    file.write(str(result1))

    file.write("\n\n2x2 Pooling, Stride 1:\n")
    file.write(str(result2))

    file.write("\n\n3x3 Pooling, Stride 1:\n")
    file.write(str(result3))

# 8. Visualize results
plt.figure(figsize=(12, 4))

plt.subplot(1, 4, 1)
plt.imshow(image, cmap="viridis")
plt.title("Original")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(result1, cmap="viridis")
plt.title("2x2 Stride 2")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(result2, cmap="viridis")
plt.title("2x2 Stride 1")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(result3, cmap="viridis")
plt.title("3x3 Stride 1")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/maxpooling_results.png",
    dpi=150
)

plt.show()

print("\nMax pooling results saved successfully!")
print("PROGRAM 3 COMPLETED!")
