import RPi.GPIO as GPIO
import time
from utils.config import HardwareConfig

class ServoController:
    def __init__(self, config: HardwareConfig):
        self.config = config
        self.setup_servo()
    
    def setup_servo(self):
        """Thiết lập servo"""
        GPIO.setup(self.config.SERVO_PIN, GPIO.OUT)
        self.servo_pwm = GPIO.PWM(self.config.SERVO_PIN, 50)  # 50Hz
        self.servo_pwm.start(0)
        self.move_home()
        print("🔄 Servo controller initialized - 2 MODE (Good/Bad)")
    
    def angle_to_duty_cycle(self, angle):
        """Chuyển góc thành duty cycle"""
        return 2 + (angle / 18)
    
    def move_to_angle(self, angle, delay=0.3):
        """Di chuyển servo đến góc chỉ định"""
        duty_cycle = self.angle_to_duty_cycle(angle)
        self.servo_pwm.ChangeDutyCycle(duty_cycle)
        time.sleep(delay)
        self.servo_pwm.ChangeDutyCycle(0)  # Stop PWM to avoid jitter
        print(f"🔄 Servo moved to {angle}°")
    
    def push_bad_fruit(self):
        """Gạt trái cây XẤU sang ngăn A"""
        print("🗑️ Pushing BAD fruit to reject bin...")
        self.move_to_angle(self.config.SERVO_PUSH_ANGLE, delay=0.5)
        # Giữ vị trí gạt đủ lâu để đẩy trái cây
        time.sleep(0.3)
        self.move_home()
    
    def move_home(self):
        """Về vị trí nghỉ (không gạt)"""
        self.move_to_angle(self.config.SERVO_HOME_ANGLE)
    
    def cleanup(self):
        """Dọn dẹp servo"""
        self.move_home()
        self.servo_pwm.stop()
        print("🔄 Servo controller cleaned up")