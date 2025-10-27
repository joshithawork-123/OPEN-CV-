import cv2
import numpy as np

# Step 1: Create a sample red blood cells image (optional)
# White background with red circles representing RBCs
img = np.ones((400, 600, 3), dtype=np.uint8) * 255  # white background

# Draw some red blood cells (circles)
np.random.seed(42)  # for consistent placement
for _ in range(30):  # 30 RBCs
    x = np.random.randint(50, 550)
    y = np.random.randint(50, 350)
    radius = np.random.randint(10, 20)
    cv2.circle(img, (x, y), radius, (0, 0, 255), -1)  # BGR: Red

cv2.imwrite(r"C:\Users\joshi\OneDrive\Documents\open cv projects\redbloodcell.jpg", img)  # save image

# Step 2: Read the image (replace with your real image if available)
image = cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\redbloodcell.jpg")

# Step 3: Convert to HSV color space
hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# Step 4: Define red color range in HSV
lower_red1 = np.array([0, 70, 50])
upper_red1 = np.array([10, 255, 255])
lower_red2 = np.array([170, 70, 50])
upper_red2 = np.array([180, 255, 255])

# Step 5: Create masks for red color
mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
mask = mask1 + mask2

# Step 6: Remove small noise using morphological operations
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)

# Step 7: Find contours and count RBCs
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 1)

print(f"Number of red blood cells detected: {len(contours)}")

# Step 8: Display results
cv2.imshow('Original Image', image)
cv2.imshow('Red Mask', mask)
cv2.waitKey(0)
cv2.destroyAllWindows()
