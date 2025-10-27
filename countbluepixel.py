# count_blue_pixels.py

import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the image
image_path = "images/ocean.jpg"
image = cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\blue.png")

# Check if image loaded
if image is None:
    print("Error: Image not found!")
    exit()

# 2. Convert image from BGR to HSV
hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# 3. Define blue color range in HSV
# Adjust these values for different shades of blue
lower_blue = np.array([90, 50, 50])
upper_blue = np.array([130, 255, 255])

# 4. Create a mask for blue pixels
mask = cv2.inRange(hsv_image, lower_blue, upper_blue)

# 5. Count blue pixels
blue_pixel_count = cv2.countNonZero(mask)
total_pixels = image.shape[0] * image.shape[1]
blue_percentage = (blue_pixel_count / total_pixels) * 100

print(f"Total pixels: {total_pixels}")
print(f"Blue pixels: {blue_pixel_count}")
print(f"Percentage of blue pixels: {blue_percentage:.2f}%")

# 6. Visualize results
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1,2,2)
plt.title("Blue Areas Mask")
plt.imshow(mask, cmap='gray')
plt.axis('off')

plt.show()
