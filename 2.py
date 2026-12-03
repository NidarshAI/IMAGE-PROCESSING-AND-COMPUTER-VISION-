# Import libraries
import cv2
import numpy as np

# Function to load image
def load_image(path):
    image = cv2.imread(path)
    if image is None:
        print("Error: Could not load image")
        exit()
    return image

# Function for translation
def translate_image(image, tx, ty):
    rows, cols = image.shape[:2]

    translation_matrix = np.float32([[1, 0, tx],
                                     [0, 1, ty]])

    translated = cv2.warpAffine(image, translation_matrix, (cols, rows))
    return translated

# Function for rotation
def rotate_image(image, angle, scale=1.0):
    rows, cols = image.shape[:2]
    center = (cols // 2, rows // 2)

    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
    rotated = cv2.warpAffine(image, rotation_matrix, (cols, rows))
    return rotated

# Function for scaling
def scale_image(image, scale_x, scale_y):
    scaled = cv2.resize(image, None, fx=scale_x, fy=scale_y,
                        interpolation=cv2.INTER_LINEAR)
    return scaled

# Main function
def main():
    # Input image path
    image_path = input("Enter the image path: ")

    image = load_image(image_path)

    # User inputs
    tx = int(input("Enter translation in x direction: "))
    ty = int(input("Enter translation in y direction: "))
    angle = float(input("Enter rotation angle: "))
    scale_x = float(input("Enter scaling factor for x: "))
    scale_y = float(input("Enter scaling factor for y: "))

    # Apply transformations
    translated = translate_image(image, tx, ty)
    rotated = rotate_image(image, angle, 1.0)
    scaled = scale_image(image, scale_x, scale_y)

    # Show images
    cv2.imshow("Original Image", image)
    cv2.imshow("Translated Image", translated)
    cv2.imshow("Rotated Image", rotated)
    cv2.imshow("Scaled Image", scaled)

    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Run program
if __name__ == "__main__":
    main()