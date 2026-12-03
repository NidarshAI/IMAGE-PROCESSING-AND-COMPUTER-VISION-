# Import libraries
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

# Load image (make sure image.jpg is in same folder)
img = mpimg.imread('image.png')

# Get image shape
h, w = img.shape[:2]

# Find center (midpoints)
mid_h, mid_w = h // 2, w // 2

# Split into 4 quadrants
top_left = img[0:mid_h, 0:mid_w]
top_right = img[0:mid_h, mid_w:w]
bottom_left = img[mid_h:h, 0:mid_w]
bottom_right = img[mid_h:h, mid_w:w]

# Labels
quadrants = ["Top Left", "Top Right", "Bottom Left", "Bottom Right"]

# Store images
images = [top_left, top_right, bottom_left, bottom_right]

# Create subplot (2x2)
fig, axes = plt.subplots(2, 2)

# Loop and display
k = 0
for i in range(2):
    for j in range(2):
        axes[i, j].imshow(images[k])
        axes[i, j].set_title(quadrants[k])
        axes[i, j].axis("off")
        k += 1

# Adjust layout and show
plt.tight_layout()
plt.show()