import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the image
image = cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\pills.png")
if image is None:
    print("Error: Image not found. Check the path!")
    exit()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Apply Gaussian blur to reduce noise
blur = cv2.GaussianBlur(gray, (7, 7), 0)

# Thresholding to separate pills from tray
_, thresh = cv2.threshold(blur, 120, 255, cv2.THRESH_BINARY_INV)  # Adjust 120 as needed

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw contours and count pills
pill_count = 0
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area > 100:  # Ignore tiny noise, adjust threshold if needed
        pill_count += 1
        cv2.drawContours(image, [cnt], -1, (0, 255, 0), 2)

# Display results
print(f"Total pills detected: {pill_count}")

# Show images
plt.figure(figsize=(12,6))
plt.subplot(1,2,1)
plt.title("Thresholded Image")
plt.imshow(thresh, cmap='gray')
plt.subplot(1,2,2)
plt.title("Pills Detected")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.show()
