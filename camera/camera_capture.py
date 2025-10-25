import cv2
import time
from utils.config import CameraConfig

class CameraCapture:
    def __init__(self, config: CameraConfig):
        self.config = config
        self.cap = None
        self.initialize_camera()
    
    def initialize_camera(self):
        """Khởi tạo camera"""
        self.cap = cv2.VideoCapture(self.config.CAMERA_ID)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.FPS)
        
        if not self.cap.isOpened():
            raise Exception("Cannot open camera")
        
        print("📷 Camera initialized successfully")
    
    def get_frame(self):
        """Lấy frame từ camera"""
        ret, frame = self.cap.read()
        if not ret:
            raise Exception("Failed to capture frame")
        return frame
    
    def get_roi_frame(self, frame):
        """Lấy vùng quan tâm (ROI) từ frame"""
        roi = frame[
            self.config.ROI_Y:self.config.ROI_Y + self.config.ROI_HEIGHT,
            self.config.ROI_X:self.config.ROI_X + self.config.ROI_WIDTH
        ]
        return roi
    
    def draw_roi_on_frame(self, frame):
        """Vẽ ROI lên frame để hiển thị"""
        cv2.rectangle(frame, 
                     (self.config.ROI_X, self.config.ROI_Y),
                     (self.config.ROI_X + self.config.ROI_WIDTH, 
                      self.config.ROI_Y + self.config.ROI_HEIGHT),
                     (255, 255, 0), 2)
        return frame
    
    def release(self):
        """Giải phóng camera"""
        if self.cap:
            self.cap.release()
        print("📷 Camera released")