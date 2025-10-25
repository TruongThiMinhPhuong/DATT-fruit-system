import os
from dataclasses import dataclass

@dataclass
class HardwareConfig:
    # GPIO Pins
    SERVO_PIN: int = 17
    MOTOR_IN1: int = 23
    MOTOR_IN2: int = 24
    MOTOR_ENA: int = 25
    
    # Servo angles - CHỈ 2 CHẾ ĐỘ
    SERVO_PUSH_ANGLE: int = 60    # Gạt trái cây xấu sang ngăn A
    SERVO_HOME_ANGLE: int = 90    # Vị trí nghỉ (không gạt)
    
    # Motor speeds
    MOTOR_NORMAL_SPEED: int = 70
    MOTOR_SLOW_SPEED: int = 30

@dataclass
class CameraConfig:
    CAMERA_ID: int = 0
    FRAME_WIDTH: int = 640
    FRAME_HEIGHT: int = 480
    FPS: int = 30
    
    # ROI settings
    ROI_X: int = 100
    ROI_Y: int = 200
    ROI_WIDTH: int = 440
    ROI_HEIGHT: int = 200

@dataclass
class DetectionConfig:
    YOLO_MODEL_PATH: str = "models/yolov8n.pt"
    CONFIDENCE_THRESHOLD: float = 0.5
    TARGET_CLASSES: list = None
    
    def __post_init__(self):
        if self.TARGET_CLASSES is None:
            self.TARGET_CLASSES = ['apple', 'orange', 'banana']

@dataclass
class ClassificationConfig:
    TFLITE_MODEL_PATH: str = "models/fruit_quality_mobilenet.tflite"
    IMAGE_SIZE: tuple = (224, 224)
    
    # CHỈ 2 LỚP CHẤT LƯỢNG
    QUALITY_CLASSES: list = None
    
    def __post_init__(self):
        if self.QUALITY_CLASSES is None:
            self.QUALITY_CLASSES = ['good', 'bad']  # Tốt/Xấu
    
    # Ngưỡng phân loại
    QUALITY_THRESHOLD: float = 0.7
    
    # Data collection
    DATASET_PATH: str = "datasets/collected_fruits"
    TRAIN_RATIO: float = 0.8
    VAL_RATIO: float = 0.2

@dataclass
class SystemConfig:
    LOG_DIR: str = "logs"
    MODEL_DIR: str = "models"
    DATASET_DIR: str = "datasets"
    CONVEYOR_SPEED_PX_PER_SEC: float = 100.0
    
    def __post_init__(self):
        # Create directories
        os.makedirs(self.LOG_DIR, exist_ok=True)
        os.makedirs(self.MODEL_DIR, exist_ok=True)
        os.makedirs(self.DATASET_DIR, exist_ok=True)
        os.makedirs(os.path.join(self.DATASET_DIR, "collected_fruits"), exist_ok=True)
        os.makedirs(os.path.join(self.DATASET_DIR, "training_data"), exist_ok=True)
        os.makedirs(os.path.join(self.DATASET_DIR, "validation_data"), exist_ok=True)