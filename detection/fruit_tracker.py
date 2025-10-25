import time
import numpy as np
from utils.config import SystemConfig

class FruitTracker:
    def __init__(self, config: SystemConfig):
        self.config = config
        self.tracked_fruits = []
        self.fruit_id_counter = 0
    
    def estimate_arrival_time(self, bbox, current_time):
        """Ước lượng thời gian đến vị trí servo"""
        x1, y1, x2, y2 = bbox
        center_x = (x1 + x2) / 2
        
        # Tính khoảng cách đến servo (giả định servo ở vị trí x=300)
        distance_to_servo = 300 - center_x
        
        # Tính thời gian dựa trên tốc độ băng chuyền
        time_to_servo = distance_to_servo / self.config.CONVEYOR_SPEED_PX_PER_SEC
        
        return current_time + time_to_servo
    
    def add_fruit(self, detection, quality_info):
        """Thêm trái cây vào hệ thống theo dõi"""
        current_time = time.time()
        servo_time = self.estimate_arrival_time(detection['bbox'], current_time)
        
        fruit_data = {
            'id': self.fruit_id_counter,
            'detection': detection,
            'quality': quality_info,
            'servo_time': servo_time,
            'detection_time': current_time,
            'sorted': False
        }
        
        self.tracked_fruits.append(fruit_data)
        self.fruit_id_counter += 1
        
        return fruit_data
    
    def get_fruits_to_sort(self, current_time):
        """Lấy danh sách trái cây cần phân loại"""
        fruits_to_sort = []
        
        for fruit in self.tracked_fruits:
            if not fruit['sorted'] and current_time >= fruit['servo_time']:
                fruits_to_sort.append(fruit)
                fruit['sorted'] = True  # Đánh dấu đã xử lý
        
        return fruits_to_sort
    
    def cleanup_old_fruits(self, current_time, timeout=5.0):
        """Dọn dẹp trái cây cũ"""
        self.tracked_fruits = [
            fruit for fruit in self.tracked_fruits
            if current_time - fruit['detection_time'] < timeout
        ]