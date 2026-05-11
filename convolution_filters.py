"""
convolution_filters.py
======================
"""

import numpy as np
import cv2
import os
import matplotlib.pyplot as plt


# =========================================================
# 1. IMAGE LOADING
# =========================================================

def image_load(image_path: str, channel=1):

    assert os.path.isfile(image_path), f"File not found: {image_path}"
    assert channel in (1, 3), "channel must be 1 (gray) or 3 (RGB)"

    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    assert img is not None, "Error loading image"

    if channel == 1:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
        return gray

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return rgb


# =========================================================
# 2. CONVOLUTION 
# =========================================================

def convolve_channel(image, kernel):

    assert len(image.shape) == 2
    assert kernel.shape[0] == kernel.shape[1]
    assert kernel.shape[0] % 2 == 1

    h, w = image.shape
    k = kernel.shape[0]
    p = k // 2

    padded = np.pad(image, ((p, p), (p, p)), mode="reflect")

    output = np.zeros((h, w), dtype=np.float32)

    for i in range(h):
        for j in range(w):
            region = padded[i:i+k, j:j+k]
            output[i, j] = np.sum(region * kernel)

    return output


# =========================================================
# 3. APPLY CONVOLUTION (GRAY + RGB)
# =========================================================

def apply_convolution(image, kernel, padding_mode="reflect"):

    assert isinstance(image, np.ndarray)
    assert isinstance(kernel, np.ndarray)
    assert len(kernel.shape) == 2

    # RGB image
    if len(image.shape) == 3:

        h, w, c = image.shape
        output = np.zeros((h, w, c), dtype=np.float32)

        for i in range(c):
            output[:, :, i] = convolve_channel(image[:, :, i], kernel)

    # grayscale image
    else:
        output = convolve_channel(image, kernel)

    return np.clip(output, 0, 255).astype(np.uint8)


# =========================================================
# 4. DISPLAY FUNCTION
# =========================================================

def display_all_filters(original, results, titles):

    n = len(results) + 1

    plt.figure(figsize=(4*n, 4))

    # original
    plt.subplot(1, n, 1)
    plt.imshow(original, cmap="gray" if len(original.shape) == 2 else None)
    plt.title("Original")
    plt.axis("off")

    # results
    for i, (img, title) in enumerate(zip(results, titles), start=2):
        plt.subplot(1, n, i)
        plt.imshow(img, cmap="gray" if len(img.shape) == 2 else None)
        plt.title(title)
        plt.axis("off")

    plt.tight_layout()
    plt.show()


# =========================================================
# 5. FILTERS 
# =========================================================

# Blur
blur_3x3 = np.ones((3,3)) / 9
blur_5x5 = np.ones((5,5)) / 25

# Gaussian
gaussian_3x3 = np.array([
    [1,2,1],
    [2,4,2],
    [1,2,1]
]) / 16

# Sharpen
sharpen_3x3 = np.array([
    [0,-1,0],
    [-1,5,-1],
    [0,-1,0]
])

# Edge detection
edge_all = np.array([
    [-1,-1,-1],
    [-1, 8,-1],
    [-1,-1,-1]
])

# Sobel
sobel_h = np.array([
    [-1,0,1],
    [-2,0,2],
    [-1,0,1]
])

sobel_v = np.array([
    [-1,-2,-1],
    [0,0,0],
    [1,2,1]
])

# Emboss
emboss = np.array([
    [-2,-1,0],
    [-1,1,1],
    [0,1,2]
])