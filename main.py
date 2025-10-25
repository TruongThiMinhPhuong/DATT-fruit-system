import cv2
import time
import RPi.GPIO as GPIO
from utils.config import *
from camera.camera_capture import CameraCapture
from hardware.motor_controller import MotorController
from hardware.servo_controller import ServoController
from detection.yolo_detector import YOLODetector
from detection.fruit_tracker import FruitTracker
from classification.quality_classifier import QualityClassifier

class FruitSortingSystem:
    def __init__(self):
        # Load configurations
        self.hw_config = HardwareConfig()
        self.cam_config = CameraConfig()
        self.det_config = DetectionConfig()
        self.cls_config = ClassificationConfig()
        self.sys_config = SystemConfig()
        
        # Initialize components
        self.setup_gpio()
        self.camera = CameraCapture(self.cam_config)
        self.motor = MotorController(self.hw_config)
        self.servo = ServoController(self.hw_config)
        self.detector = YOLODetector(self.det_config)
        self.tracker = FruitTracker(self.sys_config)
        self.classifier = QualityClassifier(self.cls_config)
        
        # System state
        self.running = True
        self.sorting_enabled = True
        
        # Statistics
        self.stats = {'good': 0, 'bad': 0, 'total': 0}
    
    def setup_gpio(self):
        """Thiết lập GPIO"""
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
    
    def process_frame(self, frame):
        """Xử lý một frame"""
        # Lấy ROI
        roi = self.camera.get_roi_frame(frame)
        
        # Phát hiện trái cây
        detections = self.detector.detect(roi)
        current_time = time.time()
        
        # Xử lý từng trái cây phát hiện được
        for det in detections:
            # Cắt ROI trái cây
            x1, y1, x2, y2 = det['bbox']
            fruit_roi = roi[y1:y2, x1:x2]
            
            if fruit_roi.size > 0:
                # Phân loại chất lượng - CHỈ 2 LỚP
                quality_info = self.classifier.classify(fruit_roi)
                
                # Thêm vào tracker
                fruit_data = self.tracker.add_fruit(det, quality_info)
                
                # Log kết quả
                fruit_type = det['class_name']
                quality = quality_info['quality']
                confidence = quality_info['confidence']
                
                print(f"🍎 {fruit_type} - {quality.upper()} ({confidence:.2f})")
                
                # Cập nhật thống kê
                self.stats[quality] += 1
                self.stats['total'] += 1
        
        # Kiểm tra trái cây cần phân loại
        fruits_to_sort = self.tracker.get_fruits_to_sort(current_time)
        
        for fruit in fruits_to_sort:
            if self.sorting_enabled:
                self.sort_fruit(fruit)
        
        # Dọn dẹp tracker
        self.tracker.cleanup_old_fruits(current_time)
        
        return detections, fruits_to_sort
    
    def sort_fruit(self, fruit):
        """Phân loại trái cây - CHỈ 2 CHẾ ĐỘ"""
        quality = fruit['quality']['quality']
        fruit_type = fruit['detection']['class_name']
        
        if quality == 'bad':  # XẤU → gạt sang ngăn A
            self.servo.push_bad_fruit()
            print(f"🗑️ Sorted {fruit_type} to BAD bin")
        else:  # TỐT → không gạt, để đi tiếp
            print(f"⭐ {fruit_type} is GOOD - Let it pass")
            # Servo giữ nguyên vị trí home
    
    def draw_statistics(self, frame):
        """Vẽ thống kê lên frame"""
        stats_text = [
            f"Total: {self.stats['total']}",
            f"Good: {self.stats['good']}",
            f"Bad: {self.stats['bad']}",
            f"Sorting: {'ON' if self.sorting_enabled else 'OFF'}"
        ]
        
        for i, text in enumerate(stats_text):
            cv2.putText(frame, text, (10, 30 + i*25), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return frame
    
    def run(self):
        """Chạy hệ thống chính"""
        print("🚀 Starting 2-Class Fruit Sorting System...")
        print("🎯 Mode: GOOD fruits pass through, BAD fruits get pushed to reject bin")
        
        try:
            # Bắt đầu băng chuyền
            self.motor.forward(self.hw_config.MOTOR_NORMAL_SPEED)
            
            while self.running:
                start_time = time.time()
                
                # Đọc frame
                frame = self.camera.get_frame()
                
                # Xử lý
                detections, sorted_fruits = self.process_frame(frame)
                
                # Hiển thị
                display_frame = self.camera.draw_roi_on_frame(frame)
                display_frame = self.detector.draw_detections(display_frame, detections)
                display_frame = self.draw_statistics(display_frame)
                
                # Hướng dẫn điều khiển
                cv2.putText(display_frame, "Press 'q': Quit, 's': Toggle Sorting", 
                           (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                cv2.imshow('2-Class Fruit Sorting System', display_frame)
                
                # Điều khiển
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('s'):  # Toggle sorting
                    self.sorting_enabled = not self.sorting_enabled
                    status = "ENABLED" if self.sorting_enabled else "DISABLED"
                    print(f"🔧 Sorting {status}")
                
                # Giới hạn FPS
                processing_time = time.time() - start_time
                if processing_time < 0.033:  # ~30 FPS
                    time.sleep(0.033 - processing_time)
                    
        except KeyboardInterrupt:
            print("\n⏹️ Stopping system...")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Dọn dẹp tài nguyên"""
        print("🧹 Cleaning up...")
        print(f"📊 Final Statistics: {self.stats['good']} GOOD, {self.stats['bad']} BAD")
        self.motor.stop()
        self.servo.cleanup()
        self.camera.release()
        cv2.destroyAllWindows()
        GPIO.cleanup()
        print("✅ Cleanup completed!")

if __name__ == "__main__":
    system = FruitSortingSystem()
    system.run()