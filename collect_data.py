from classification.data_collector import DataCollector
from detection.yolo_detector import YOLODetector
from camera.camera_capture import CameraCapture
from utils.config import CameraConfig, DetectionConfig, ClassificationConfig
import time

def main():
    # Initialize components
    cam_config = CameraConfig()
    det_config = DetectionConfig()
    cls_config = ClassificationConfig()
    
    camera = CameraCapture(cam_config)
    detector = YOLODetector(det_config)
    collector = DataCollector(cls_config)
    
    print("🎯 Starting data collection...")
    print("Press 1-4 to classify quality:")
    print("1: Excellent, 2: Good, 3: Fair, 4: Poor")
    print("Press 'q' to quit")
    
    try:
        collector.auto_collect(detector, camera, duration=3600)  # 1 hour
    except KeyboardInterrupt:
        print("\n⏹️ Data collection stopped by user")
    finally:
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()