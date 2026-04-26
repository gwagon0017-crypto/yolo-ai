# yolo_ai.py
import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO
model = YOLO("yolov8n.pt")

# Mac Web Camera (OpenCV)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break
    
    # AI Detection
    results = model(frame, verbose=False)
    annotated = results[0].plot()
    
    cv2.imshow("Mac AI Camera", annotated)
    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()