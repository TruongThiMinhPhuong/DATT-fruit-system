import cv2
import numpy as np

class ImagePreprocessor:
    """Tiền xử lý ảnh cho hệ thống"""
    
    @staticmethod
    def preprocess_for_detection(image):
        """Tiền xử lý ảnh cho YOLO detection"""
        # Resize để tăng tốc
        resized = cv2.resize(image, (320, 320))
        # Chuẩn hóa
        normalized = resized.astype(np.float32) / 255.0
        return normalized
    
    @staticmethod
    def preprocess_for_classification(image, target_size=(224, 224)):
        """Tiền xử lý ảnh cho classification"""
        # Resize về kích thước model
        resized = cv2.resize(image, target_size)
        # Chuyển BGR to RGB
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        # Chuẩn hóa
        normalized = rgb.astype(np.float32) / 255.0
        return normalized
    
    @staticmethod
    def enhance_image(image):
        """Tăng cường chất lượng ảnh"""
        # Lọc nhiễu
        denoised = cv2.medianBlur(image, 5)
        
        # Tăng contrast bằng CLAHE
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        lab[:,:,0] = cv2.createCLAHE(clipLimit=2.0).apply(lab[:,:,0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return enhanced
    
    @staticmethod
    def extract_roi(image, bbox):
        """Cắt vùng quan tâm từ bounding box"""
        x1, y1, x2, y2 = bbox
        roi = image[y1:y2, x1:x2]
        return roi