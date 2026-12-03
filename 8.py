# Import libraries
import cv2
import numpy as np

# ------------------ HAAR CASCADE (FACE DETECTION) ------------------

img1 = cv2.imread('faces.png')

if img1 is None:
    print("Error loading face image")
    exit()

haar_img = img1.copy()

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

# Convert to grayscale
gray = cv2.cvtColor(haar_img, cv2.COLOR_BGR2GRAY)

# Detect faces
faces = face_cascade.detectMultiScale(gray, 1.1, 4)

# Draw rectangles
for (x, y, w, h) in faces:
    cv2.rectangle(haar_img, (x, y), (x + w, y + h), (255, 0, 0), 2)


# ------------------ HOG (PEOPLE DETECTION) ------------------

img2 = cv2.imread('peopl.png')

if img2 is None:
    print("Error loading people image")
    exit()

hog_img = img2.copy()

# Initialize HOG descriptor
hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

# Detect people
boxes, weights = hog.detectMultiScale(hog_img, winStride=(8, 8))

# Draw rectangles
for (x, y, w, h) in boxes:
    cv2.rectangle(hog_img, (x, y), (x + w, y + h), (0, 255, 0), 2)


# ------------------ YOLO (OBJECT DETECTION) ------------------

# Requires: pip install ultralytics
from ultralytics import YOLO

img3 = cv2.imread('object.png')

if img3 is None:
    print("Error loading object image")
    exit()

# Load YOLO model (auto-downloads if not present)
model = YOLO('yolov8n.pt')

# Perform detection
results = model(img3)

# Get plotted image
yolo_img = results[0].plot()


# ------------------ DISPLAY ------------------

# Resize for uniform display
haar_img = cv2.resize(haar_img, (400, 300))
hog_img = cv2.resize(hog_img, (400, 300))
yolo_img = cv2.resize(yolo_img, (400, 300))

# Show outputs
cv2.imshow("Haar Cascade (Face Detection)", haar_img)
cv2.imshow("HOG (People Detection)", hog_img)
cv2.imshow("YOLO (Object Detection)", yolo_img)

cv2.waitKey(0)
cv2.destroyAllWindows()