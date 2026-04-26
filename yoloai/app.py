import base64
import cv2
import numpy as np
from flask import Flask, render_template
from flask_socketio import SocketIO, emit
from ultralytics import YOLO

app = Flask(__name__)
app.config['SECRET_KEY'] = 'secret!'
# Initialize SocketIO with CORS allowed
socketio = SocketIO(app, cors_allowed_origins="*")

# Load the YOLOv8 model once
model = YOLO("yolov8n.pt")

@app.route('/')
def index():
    return render_template('index.html')

@socketio.on('image')
def handle_image(data):
    """
    Receives raw binary image from the client via WebSockets,
    runs YOLOv8 object detection, and emits the annotated image back as binary.
    """
    try:
        # data is now raw bytes from the JPEG blob
        nparr = np.frombuffer(data, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is not None:
            # Run YOLO inference (imgsz=320 for faster processing)
            results = model(frame, verbose=False, imgsz=320)
            
            # Extract bounding boxes, labels, and confidences
            boxes_data = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = results[0].names[cls_id]
                boxes_data.append({
                    'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                    'conf': conf, 'label': label
                })
            
            # Send lightweight JSON data back instead of heavy images
            emit('detections', boxes_data)
            
    except Exception as e:
        print(f"Error processing image: {e}")

if __name__ == '__main__':
    # Run the application using SocketIO's web server
    socketio.run(app, debug=True, host='0.0.0.0', port=5000)
