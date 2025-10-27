import cv2
import numpy as np

# Load image
image = cv2.imread('underwater.jpg')

# Check if image loaded
if image is None:
    print("Image not found!")
    exit()

# Function for gamma correction
def adjust_gamma(img, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(img, table)

# Apply gamma correction (gamma < 1 brightens image)
gamma = 0.5
brightened = adjust_gamma(image, gamma=gamma)

# Show original and brightened images
cv2.imshow("Original Image", image)
cv2.imshow("Brightened Image", brightened)

# Save brightened image
cv2.imwrite("brightened_underwater.jpg", brightened)

cv2.waitKey(0)
cv2.destroyAllWindows()
