import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import os
import cv2
from sklearn.model_selection import train_test_split
from utils.config import ClassificationConfig

class ModelTrainer:
    def __init__(self, config: ClassificationConfig):
        self.config = config
    
    def load_dataset(self):
        """Tải dataset từ thư mục - CHỈ 2 LỚP"""
        images = []
        labels = []
        
        for quality_idx, quality_class in enumerate(self.config.QUALITY_CLASSES):  # ['good', 'bad']
            quality_dir = os.path.join(self.config.DATASET_PATH, quality_class)
            
            if not os.path.exists(quality_dir):
                print(f"⚠️ Warning: Directory {quality_dir} not found")
                continue
                
            for filename in os.listdir(quality_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(quality_dir, filename)
                    image = cv2.imread(img_path)
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    image = cv2.resize(image, self.config.IMAGE_SIZE)
                    
                    images.append(image)
                    labels.append(quality_idx)  # 0=good, 1=bad
        
        return np.array(images), np.array(labels)
    
    def create_model(self):
        """Tạo model MobileNetV2 cho 2 lớp"""
        base_model = keras.applications.MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=(*self.config.IMAGE_SIZE, 3)
        )
        
        # Freeze base model
        base_model.trainable = False
        
        model = keras.Sequential([
            base_model,
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.2),
            layers.Dense(64, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(len(self.config.QUALITY_CLASSES), activation='softmax')  # 2 outputs
        ])
        
        return model
    
    def train(self, epochs=20):
        """Huấn luyện model cho 2 lớp"""
        print("🎯 Loading dataset for 2-class classification...")
        images, labels = self.load_dataset()
        
        if len(images) == 0:
            raise Exception("No training data found! Please collect data first.")
        
        print(f"📊 Dataset stats: {len(images)} total images")
        print(f"📊 Class distribution: {np.sum(labels==0)} GOOD, {np.sum(labels==1)} BAD")
        
        # Chuẩn hóa
        images = images.astype('float32') / 255.0
        
        # Chia dataset
        X_train, X_val, y_train, y_val = train_test_split(
            images, labels, 
            test_size=self.config.VAL_RATIO,
            stratify=labels,
            random_state=42
        )
        
        print(f"📊 Training: {len(X_train)}, Validation: {len(X_val)}")
        
        # Tạo model
        model = self.create_model()
        
        # Compile
        model.compile(
            optimizer='adam',
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(patience=3),
            keras.callbacks.ModelCheckpoint(
                os.path.join(self.config.MODEL_DIR, "best_2class_model.h5"),
                save_best_only=True,
                monitor='val_accuracy'
            )
        ]
        
        # Train
        print("🚀 Starting 2-class training...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=32,
            callbacks=callbacks,
            verbose=1
        )
        
        # Đánh giá model
        val_loss, val_accuracy = model.evaluate(X_val, y_val, verbose=0)
        print(f"✅ Training completed! Validation Accuracy: {val_accuracy:.4f}")
        
        # Lưu model final
        model_path = os.path.join(self.config.MODEL_DIR, "fruit_quality_2class.h5")
        model.save(model_path)
        
        # Convert to TFLite
        self.convert_to_tflite(model)
        
        print(f"💾 Model saved: {model_path}")
        return history
    
    def convert_to_tflite(self, model):
        """Chuyển đổi model sang TFLite"""
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        tflite_model = converter.convert()
        
        tflite_path = self.config.TFLITE_MODEL_PATH
        with open(tflite_path, 'wb') as f:
            f.write(tflite_model)
        
        print(f"📱 TFLite model saved: {tflite_path}")