import cv2
import matplotlib.pyplot as plt

# 1. Load the image
image = cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\car.jpg")

# Check if image is loaded
if image is None:
    print("Error: Image not found!")
    exit()

# 2. Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 3. Apply Gaussian blur to reduce noise
blur = cv2.GaussianBlur(gray, (5, 5), 0)

# 4. Apply Canny edge detection
edges = cv2.Canny(blur, threshold1=50, threshold2=150)

# 5. Optional: Find contours of the car
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# 6. Draw contours on original image
outlined_image = image.copy()
cv2.drawContours(outlined_image, contours, -1, (0, 255, 0), 2)  # green outline

# 7. Display results
plt.figure(figsize=(12,6))

plt.subplot(1,3,1)
plt.title("Original Image")
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.subplot(1,3,2)
plt.title("Canny Edges")
plt.imshow(edges, cmap='gray')
plt.axis('off')

plt.subplot(1,3,3)
plt.title("Car Outline")
plt.imshow(cv2.cvtColor(outlined_image, cv2.COLOR_BGR2RGB))
plt.axis('off')

plt.show()
