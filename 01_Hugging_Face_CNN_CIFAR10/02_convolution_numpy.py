
import os
import numpy as np
import matplotlib.pyplot as plt

# Create output folder
os.makedirs("outputs", exist_ok=True)

print("=" * 45)
print("       CONVOLUTION USING NUMPY")
print("=" * 45)

# 1. Input image
image = np.array([
    [1, 2, 3, 0, 1],
    [4, 5, 6, 1, 2],
    [7, 8, 9, 2, 3],
    [1, 2, 3, 4, 5],
    [4, 5, 6, 7, 8]
])

# 2. Define 3x3 kernel
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])

# 3. Convolution function
def convolution(image, kernel, stride=1, padding=0):

    image = np.pad(
        image,
        ((padding, padding), (padding, padding)),
        mode="constant"
    )

    h, w = image.shape
    kh, kw = kernel.shape

    out_h = (h - kh) // stride + 1
    out_w = (w - kw) // stride + 1

    output = np.zeros((out_h, out_w))

    for i in range(out_h):
        for j in range(out_w):

            region = image[
                i * stride:i * stride + kh,
                j * stride:j * stride + kw
            ]

            output[i, j] = np.sum(region * kernel)

    return output

# 4. Experiment 1: Kernel 3x3, stride 1
result1 = convolution(
    image, kernel, stride=1, padding=0
)

# 5. Experiment 2: Stride 2
result2 = convolution(
    image, kernel, stride=2, padding=0
)

# 6. Experiment 3: Padding 1
result3 = convolution(
    image, kernel, stride=1, padding=1
)

# 7. Display results
print("\nOriginal Image:\n", image)

print("\nKernel:\n", kernel)

print("\nOutput - Stride 1:\n", result1)

print("\nOutput - Stride 2:\n", result2)

print("\nOutput - Padding 1:\n", result3)

# 8. Save numerical results
with open(
    "outputs/convolution_results.txt",
    "w"
) as file:

    file.write("CONVOLUTION RESULTS\n")
    file.write("\nOriginal Image:\n")
    file.write(str(image))

    file.write("\n\nKernel:\n")
    file.write(str(kernel))

    file.write("\n\nStride 1:\n")
    file.write(str(result1))

    file.write("\n\nStride 2:\n")
    file.write(str(result2))

    file.write("\n\nPadding 1:\n")
    file.write(str(result3))

# 9. Visualize results
plt.figure(figsize=(12, 4))

plt.subplot(1, 4, 1)
plt.imshow(image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 4, 2)
plt.imshow(result1, cmap="gray")
plt.title("Stride 1")
plt.axis("off")

plt.subplot(1, 4, 3)
plt.imshow(result2, cmap="gray")
plt.title("Stride 2")
plt.axis("off")

plt.subplot(1, 4, 4)
plt.imshow(result3, cmap="gray")
plt.title("Padding 1")
plt.axis("off")

plt.tight_layout()

plt.savefig(
    "outputs/convolution_results.png",
    dpi=150
)

plt.show()

print("\nConvolution results saved successfully!")
print("PROGRAM 2 COMPLETED!")
