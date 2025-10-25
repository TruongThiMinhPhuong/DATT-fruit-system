from ultralytics import YOLO
import cv2
import numpy as np
from utils.config import DetectionConfig

class YOLODetector:
    def __init__(self, config: DetectionConfig):
        self.config = config
        self.model = YOLO(self.config.YOLO_MODEL_PATH)
        print("🎯 YOLO detector initialized")
    
    def detect(self, frame):
        """Phát hiện vật thể trong frame"""
        # Resize để tăng tốc độ xử lý
        small_frame = cv2.resize(frame, (320, 320))
        
        results = self.model(small_frame, conf=self.config.CONFIDENCE_THRESHOLD, verbose=False)
        detections = []
        
        for result in results:
            if result.boxes is not None:
                for box in result.boxes:
                    conf = box.conf.item()
                    cls_id = int(box.cls.item())
                    cls_name = self.model.names[cls_name]
                    
                    if cls_name in self.config.TARGET_CLASSES:
                        # Scale bbox về kích thước gốc
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        x1 = int(x1 * frame.shape[1] / 320)
                        y1 = int(y1 * frame.shape[0] / 320)
                        x2 = int(x2 * frame.shape[1] / 320)
                        y2 = int(y2 * frame.shape[0] / 320)
                        
                        detections.append({
                            'bbox': [x1, y1, x2, y2],
                            'confidence': conf,
                            'class_name': cls_name,
                            'class_id': cls_id
                        })
        
        return detections
    
    def draw_detections(self, frame, detections):
        """Vẽ bounding boxes lên frame"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            label = f"{det['class_name']} {det['confidence']:.2f}"
            cv2.putText(frame, label, (x1, y1-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame