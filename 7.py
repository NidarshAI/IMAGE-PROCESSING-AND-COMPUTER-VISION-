# Import libraries
import cv2
import numpy as np

# Load image
image = cv2.imread('image.png')

if image is None:
    print("Error loading image")
    exit()

# Resize image
image = cv2.resize(image, (300, 300))

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Convert to binary
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

# Create kernel
kernel = np.ones((3, 3), np.uint8)

# Morphological operations
erosion = cv2.erode(binary, kernel, iterations=1)
dilation = cv2.dilate(binary, kernel, iterations=1)
opening = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
closing = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

# Convert grayscale to BGR for display
def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

binary = to_bgr(binary)
erosion = to_bgr(erosion)
dilation = to_bgr(dilation)
opening = to_bgr(opening)
closing = to_bgr(closing)

# Label function
def label(img, text):
    cv2.putText(img, text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    return img

# Add labels
image = label(image, "Original")
binary = label(binary, "Binary")
erosion = label(erosion, "Erosion")
dilation = label(dilation, "Dilation")
opening = label(opening, "Opening")
closing = label(closing, "Closing")

# Arrange images
top = cv2.hconcat([image, binary, erosion])
bottom = cv2.hconcat([dilation, opening, closing])
final = cv2.vconcat([top, bottom])

# Show output
cv2.imshow("Morphological Operations", final)

cv2.waitKey(0)
cv2.destroyAllWindows()