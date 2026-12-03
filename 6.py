# Import libraries
import cv2
import numpy as np

# Load image
image = cv2.imread('image.png')

if image is None:
    print("Error loading image")
    exit()

# Resize image
image = cv2.resize(image, (500, 300))

# Apply Gaussian Blur
gaussian = cv2.GaussianBlur(image, (5, 5), 0)

# Apply Median Blur
median = cv2.medianBlur(image, 5)

# Apply Laplacian (Edge detection)
laplacian = cv2.Laplacian(image, cv2.CV_64F)

# Convert Laplacian to proper format
laplacian = cv2.convertScaleAbs(laplacian)

# Label function
def label(img, text):
    cv2.putText(img, text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    return img

# Add labels
image = label(image, "Original")
gaussian = label(gaussian, "Gaussian")
median = label(median, "Median")
laplacian = label(laplacian, "Laplacian")

# Combine images
top = cv2.hconcat([image, gaussian])
bottom = cv2.hconcat([median, laplacian])
final = cv2.vconcat([top, bottom])

# Show result
cv2.imshow("Spatial Filters", final)

cv2.waitKey(0)
cv2.destroyAllWindows()