# Import libraries
import cv2
import numpy as np

# Load image in grayscale
image = cv2.imread('image.png', 0)

if image is None:
    print("Error loading image")
    exit()

# Resize image
image = cv2.resize(image, (300, 300))

# Convert to binary
_, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

# Create kernel
kernel = np.ones((3, 3), np.uint8)

# Erosion and Dilation
eroded = cv2.erode(binary, kernel, iterations=1)
dilated = cv2.dilate(binary, kernel, iterations=1)

# Edge detection using difference
edge_erosion = cv2.absdiff(binary, eroded)
edge_dilation = cv2.absdiff(dilated, binary)

# Convert to BGR for labeling
def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

binary = to_bgr(binary)
eroded = to_bgr(eroded)
dilated = to_bgr(dilated)
edge_erosion = to_bgr(edge_erosion)
edge_dilation = to_bgr(edge_dilation)

# Label function
def label(img, text):
    cv2.putText(img, text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    return img

binary = label(binary, "Original")
eroded = label(eroded, "Eroded")
dilated = label(dilated, "Dilated")
edge_erosion = label(edge_erosion, "Edge (Erosion)")
edge_dilation = label(edge_dilation, "Edge (Dilation)")

# Create blank image
blank = np.zeros_like(binary)

# Arrange images
top = cv2.hconcat([binary, eroded, dilated])
bottom = cv2.hconcat([edge_erosion, edge_dilation, blank])
final = cv2.vconcat([top, bottom])

# Show output
cv2.imshow("Erosion vs Dilation Edge Detection", final)

cv2.waitKey(0)
cv2.destroyAllWindows()