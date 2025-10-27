import cv2

# Step 1: Read your image
# Replace 'your_buttons.jpg' with the path to your image
image = cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\buttons1.webp")

if image is None:
    print("Error: Image not found. Check the file path.")
    exit()

# Step 2: Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Step 3: Apply Otsu's thresholding
# THRESH_BINARY_INV if buttons are darker than background
_, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

# Step 4: Optional: Remove small noise using morphological operations
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

# Step 5: Find contours of buttons
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Draw rectangles around buttons
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Step 6: Display results
cv2.imshow('Original Image', cv2.imread(r"C:\Users\joshi\OneDrive\Documents\open cv projects\buttons1.webp"))
cv2.imshow('Binary Buttons', binary)
cv2.imshow('Detected Buttons', image)

print(f"Number of buttons detected: {len(contours)}")

cv2.waitKey(0)
cv2.destroyAllWindows()
