import RPi.GPIO as GPIO
import time
from utils.config import HardwareConfig

class MotorController:
    def __init__(self, config: HardwareConfig):
        self.config = config
        self.setup_gpio()
    
    def setup_gpio(self):
        """Thiết lập GPIO cho motor"""
        GPIO.setup(self.config.MOTOR_IN1, GPIO.OUT)
        GPIO.setup(self.config.MOTOR_IN2, GPIO.OUT)
        GPIO.setup(self.config.MOTOR_ENA, GPIO.OUT)
        
        self.motor_pwm = GPIO.PWM(self.config.MOTOR_ENA, 1000)
        self.motor_pwm.start(0)
        print("🏭 Motor controller initialized")
    
    def set_speed(self, speed):
        """Đặt tốc độ motor (0-100%)"""
        self.motor_pwm.ChangeDutyCycle(speed)
    
    def forward(self, speed=None):
        """Chạy tiến"""
        if speed is not None:
            self.set_speed(speed)
        GPIO.output(self.config.MOTOR_IN1, GPIO.HIGH)
        GPIO.output(self.config.MOTOR_IN2, GPIO.LOW)
    
    def backward(self, speed=None):
        """Chạy lùi"""
        if speed is not None:
            self.set_speed(speed)
        GPIO.output(self.config.MOTOR_IN1, GPIO.LOW)
        GPIO.output(self.config.MOTOR_IN2, GPIO.HIGH)
    
    def stop(self):
        """Dừng motor"""
        self.set_speed(0)
        GPIO.output(self.config.MOTOR_IN1, GPIO.LOW)
        GPIO.output(self.config.MOTOR_IN2, GPIO.LOW)
    
    def cleanup(self):
        """Dọn dẹp GPIO"""
        self.stop()
        self.motor_pwm.stop()
        print("🏭 Motor controller cleaned up")