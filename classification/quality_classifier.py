import tflite_runtime.interpreter as tflite
import numpy as np
import cv2
from utils.config import ClassificationConfig

class QualityClassifier:
    def __init__(self, config: ClassificationConfig):
        self.config = config
        self.interpreter = tflite.Interpreter(model_path=config.TFLITE_MODEL_PATH)
        self.interpreter.allocate_tensors()
        
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        
        print("🔍 Quality classifier initialized - 2 CLASSES (Good/Bad)")
    
    def preprocess_image(self, image):
        """Tiền xử lý ảnh đầu vào"""
        # Resize về kích thước model yêu cầu
        input_shape = self.input_details[0]['shape']
        target_size = (input_shape[1], input_shape[2])
        
        resized = cv2.resize(image, target_size)
        normalized = resized.astype(np.float32) / 255.0
        input_data = np.expand_dims(normalized, axis=0)
        
        return input_data
    
    def classify(self, image):
        """Phân loại chất lượng trái cây - CHỈ 2 LỚP"""
        input_data = self.preprocess_image(image)
        
        # Chạy inference
        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()
        
        # Lấy kết quả
        output_data = self.interpreter.get_tensor(self.output_details[0]['index'])
        
        # Model output: [probability_good, probability_bad]
        prob_good = output_data[0][0]
        prob_bad = output_data[0][1]
        
        # Quyết định dựa trên ngưỡng
        if prob_good >= self.config.QUALITY_THRESHOLD:
            quality = 'good'
            confidence = prob_good
        else:
            quality = 'bad'
            confidence = prob_bad
        
        return {
            'quality': quality,
            'confidence': confidence,
            'prob_good': prob_good,
            'prob_bad': prob_bad
        }