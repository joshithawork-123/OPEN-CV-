# detect_circles.py
# Usage: python detect_circles.py fabric.jpg
# Output: shows image with detected circles and prints count. Also writes result.png

import sys
import cv2
import numpy as np

def hough_circle_method(img_gray, orig, debug=False):
    # Blur helps Hough reduce noise
    blurred = cv2.medianBlur(img_gray, 5)

    # Hough parameters - these are the main ones to tune
    dp = 1.2           # inverse ratio of accumulator resolution to image resolution
    minDist = 20       # min distance between detected centers
    param1 = 50        # higher threshold for Canny edge (internal)
    param2 = 30        # accumulator threshold for circle centers (smaller -> more false positives)
    minRadius = 5
    maxRadius = 100

    circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp, minDist,
                               param1=param1, param2=param2,
                               minRadius=minRadius, maxRadius=maxRadius)
    output = orig.copy()
    count = 0

    if circles is not None:
        circles = np.uint16(np.around(circles[0]))
        for (x, y, r) in circles:
            cv2.circle(output, (x, y), r, (0, 255, 0), 2)
            cv2.circle(output, (x, y), 2, (0, 128, 255), 3)
        count = len(circles)

    if debug:
        print("Hough circles:", count)
    return output, count, circles

def contour_circle_method(img_gray, orig, debug=False):
    # Use adaptive threshold or Otsu to create binary image then find contours
    blurred = cv2.GaussianBlur(img_gray, (7,7), 0)
    _, th = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Invert if dots are dark on light or vice versa
    # Count black pixels in center to heuristically choose inversion
    if np.mean(th) > 127:
        th = cv2.bitwise_not(th)

    # Morphology to clean noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5,5))
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=1)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    output = orig.copy()
    count = 0
    circle_candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 30:
            continue
        # Fit a minimum enclosing circle
        (x, y), radius = cv2.minEnclosingCircle(cnt)
        # Compute circularity: 4*pi*area / perimeter^2  (1.0 is perfect circle)
        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        # Heuristics: circularity close to 1 and reasonable radius
        if 0.6 < circularity <= 1.2 and 3 < radius < 150:
            count += 1
            circle_candidates.append((int(x), int(y), int(radius)))
            cv2.circle(output, (int(x), int(y)), int(radius), (255, 0, 0), 2)
            cv2.circle(output, (int(x), int(y)), 2, (0, 0, 255), 3)

    if debug:
        print("Contour-based circles:", count)
    return output, count, circle_candidates

def main(path):
    orig = cv2.imread(path)
    if orig is None:
        print("Could not open image:", path)
        return
    # Resize for faster processing (adjust if needed)
    scale_factor = 800.0 / max(orig.shape[:2])  # longest side -> 800 px
    if scale_factor < 1.0:
        orig = cv2.resize(orig, (int(orig.shape[1]*scale_factor), int(orig.shape[0]*scale_factor)),
                          interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)

    # Try Hough first (fast and often accurate)
    out_hough, count_hough, circles_hough = hough_circle_method(gray, orig, debug=True)

    # If Hough didn't find many circles (or found too many), try contour method
    use_contour = False
    if count_hough == 0:
        use_contour = True
    elif count_hough < 5:
        # if very few found, fallback to contour as example
        use_contour = True

    if not use_contour:
        output = out_hough
        count = count_hough
    else:
        out_contour, count_contour, _ = contour_circle_method(gray, orig, debug=True)
        output = out_contour
        count = count_contour

    print("Detected circles:", count)
    # Show result
    cv2.putText(output, f"Circles: {count}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    cv2.imwrite("result.png", output)
    print("Result saved to result.png")

    # Display (press any key to close)
    cv2.imshow("Detected Circles", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect_circles.py <image>")
    else:
        main(sys.argv[1])
