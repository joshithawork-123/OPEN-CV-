import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Step 1: Load Image
# -----------------------------
image = cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\ripeapples1.png")
 # Replace with your image path
if image is None:
    print("Error: Image not found!")
    exit()

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
plt.show()

# -----------------------------
# Step 2: Convert to HSV
# -----------------------------
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# -----------------------------
# Step 3: Define Red Color Range
# -----------------------------
# Red color has two ranges in HSV
lower_red1 = np.array([0, 120, 70])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 120, 70])
upper_red2 = np.array([180, 255, 255])

# Create masks
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = mask1 + mask2

# Remove small noises
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
mask = cv2.morphologyEx(mask, cv2.MORPH_DILATE, np.ones((5,5), np.uint8))

plt.imshow(mask, cmap='gray')
plt.title("Mask for Ripe Apples")
plt.axis('off')
plt.show()

# -----------------------------
# Step 4: Detect Apples Using Contours
# -----------------------------
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw contours on original image
output = image_rgb.copy()
cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

plt.imshow(output)
plt.title(f"Detected Ripe Apples: {len(contours)}")
plt.axis('off')
plt.show()

# -----------------------------
# Step 5: Count Ripe Apples
# -----------------------------
print(f"Number of ripe apples detected: {len(contours)}")
