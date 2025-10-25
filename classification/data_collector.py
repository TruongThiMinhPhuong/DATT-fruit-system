import os
import cv2
import time
from datetime import datetime
from utils.config import ClassificationConfig

class DataCollector:
    def __init__(self, config: ClassificationConfig):
        self.config = config
        self.setup_directories()
    
    def setup_directories(self):
        """Tạo thư mục cho 2 loại chất lượng"""
        for quality in self.config.QUALITY_CLASSES:  # ['good', 'bad']
            quality_dir = os.path.join(self.config.DATASET_PATH, quality)
            os.makedirs(quality_dir, exist_ok=True)
    
    def collect_sample(self, image, quality_class, fruit_type):
        """Thu thập mẫu ảnh"""
        if quality_class not in self.config.QUALITY_CLASSES:
            raise ValueError(f"Invalid quality class: {quality_class}")
        
        # Tạo tên file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"{fruit_type}_{quality_class}_{timestamp}.jpg"
        
        # Đường dẫn lưu
        save_path = os.path.join(
            self.config.DATASET_PATH, 
            quality_class, 
            filename
        )
        
        # Lưu ảnh
        cv2.imwrite(save_path, image)
        print(f"📸 Saved {quality_class} sample: {save_path}")
        
        return save_path
    
    def auto_collect(self, detector, camera, duration=3600):
        """Thu thập tự động trong khoảng thời gian"""
        print(f"🤖 Starting auto collection for {duration} seconds...")
        print("Press 'g' for GOOD, 'b' for BAD, 'q' to quit")
        
        start_time = time.time()
        sample_count = 0
        
        while time.time() - start_time < duration:
            try:
                frame = camera.get_frame()
                roi = camera.get_roi_frame(frame)
                
                # Phát hiện trái cây
                detections = detector.detect(roi)
                
                for det in detections:
                    # Cắt ROI của trái cây
                    x1, y1, x2, y2 = det['bbox']
                    fruit_roi = roi[y1:y2, x1:x2]
                    
                    if fruit_roi.size > 0:
                        # Hiển thị để người dùng phân loại
                        display_frame = roi.copy()
                        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        # Hiển thị hướng dẫn
                        cv2.putText(display_frame, "Press 'g'=GOOD, 'b'=BAD, 'q'=QUIT", 
                                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                        cv2.putText(display_frame, f"Detected: {det['class_name']}", 
                                   (x1, y1-30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                        
                        cv2.imshow('Data Collection - 2 Classes (Good/Bad)', display_frame)
                        
                        key = cv2.waitKey(1) & 0xFF
                        if key == ord('g'):  # GOOD
                            self.collect_sample(fruit_roi, 'good', det['class_name'])
                            sample_count += 1
                            print(f"✅ Collected GOOD sample ({sample_count} total)")
                        elif key == ord('b'):  # BAD
                            self.collect_sample(fruit_roi, 'bad', det['class_name'])
                            sample_count += 1
                            print(f"❌ Collected BAD sample ({sample_count} total)")
                        elif key == ord('q'):  # QUIT
                            return
                
            except Exception as e:
                print(f"Error during auto collection: {e}")
            
            time.sleep(0.1)  # Giảm tải CPU
        
        cv2.destroyAllWindows()
        print(f"✅ Auto collection completed. Total samples: {sample_count}")