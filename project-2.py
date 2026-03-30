import cv2
import numpy as np

# Load image
image = cv2.imread("project-2.jpg.png")
output = image.copy()

# Convert to grayscale
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Threshold
_, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

defects = 0

for cnt in contours:
    area = cv2.contourArea(cnt)

    # Detect abnormal objects
    if area < 500 or area > 5000:
        defects += 1
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x,y), (x+w,y+h), (0,0,255), 2)

# Save report
with open("report.txt", "w") as f:
    f.write(f"Defective objects detected: {defects}")

# Show result
cv2.imshow("Inspection", output)
cv2.waitKey(0)
cv2.destroyAllWindows()