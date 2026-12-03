# Import libraries
import cv2
import numpy as np

# Load image
image = cv2.imread('image.png')

if image is None:
    print("Error loading image")
    exit()

# Resize image (optional)
image = cv2.resize(image, (300, 300))

# Convert to LAB color space
lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)

# Split channels
l, a, b = cv2.split(lab)

# Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
l = clahe.apply(l)

# Merge channels back
enhanced_lab = cv2.merge((l, a, b))

# Convert back to BGR
enhanced = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)

# Convert to grayscale
gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

# Thresholding (Segmentation)
_, segmented = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Convert segmented to 3-channel for display
segmented_color = cv2.cvtColor(segmented, cv2.COLOR_GRAY2BGR)

# Create blank image
blank = np.zeros_like(image)

# Combine images (top row: original + enhanced)
top = cv2.hconcat([image, enhanced])

# Bottom row: segmented + blank
bottom = cv2.hconcat([segmented_color, blank])

# Final output
final = cv2.vconcat([top, bottom])

# Show result
cv2.imshow("Enhancement and Segmentation", final)

cv2.waitKey(0)
cv2.destroyAllWindows()