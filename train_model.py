from classification.model_trainer import ModelTrainer
from utils.config import ClassificationConfig

def main():
    config = ClassificationConfig()
    trainer = ModelTrainer(config)
    
    print("🚀 Starting model training...")
    history = trainer.train(epochs=20)
    
    print("✅ Training completed!")
    print(f"📁 Model saved to: {config.TFLITE_MODEL_PATH}")

if __name__ == "__main__":
    main()