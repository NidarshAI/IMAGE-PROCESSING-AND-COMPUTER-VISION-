# Import libraries
import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.feature import local_binary_pattern

# Load image
image = cv2.imread(r'C:\Users\USER\6 th sem\ipcv\image.png')

if image is None:
    print("Error in loading image")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Edge detection using Canny
edges = cv2.Canny(gray, 100, 200)

# Local Binary Pattern (LBP) for texture
radius = 1
points = 8 * radius

lbp = local_binary_pattern(gray, points, radius, method='uniform')

# Plotting results
plt.figure(figsize=(12, 6))

# Original Image
plt.subplot(1, 3, 1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')

# Edge Image
plt.subplot(1, 3, 2)
plt.title("Edges (Canny)")
plt.imshow(edges, cmap='gray')
plt.axis('off')

# LBP Texture Image
plt.subplot(1, 3, 3)
plt.title("LBP Texture")
plt.imshow(lbp, cmap='gray')
plt.axis('off')

# Show all
plt.tight_layout()
plt.show()