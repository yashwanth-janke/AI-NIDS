#!/usr/bin/env python3
"""
Main entry point for AI-Powered Network Intrusion Detection System
"""
import os
import sys
import argparse
import threading
import time

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.config import Config
from src.data_loader import DataLoader
from src.model_trainer import ModelTrainer
from src.detector import NetworkDetector
from src.web_app import run_web_app

def train_models():
    """
    Train ML models on the dataset
    """
    print("🚀 Starting model training...")
    
    try:
        trainer = ModelTrainer()
        results = trainer.train_all_models()
        
        print("\n✅ Training completed successfully!")
        print(f"   Isolation Forest Accuracy: {results['isolation_forest_accuracy']:.4f}")
        print(f"   LSTM Accuracy: {results['lstm_accuracy']:.4f}")
        print(f"   Average Accuracy: {results['average_accuracy']:.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Training failed: {e}")
        return False

def start_detection():
    """
    Start real-time network detection
    """
    print("🔍 Starting network detection...")
    
    try:
        detector = NetworkDetector()
        detector.start_detection()
    except KeyboardInterrupt:
        print("\n🛑 Detection stopped by user")
    except Exception as e:
        print(f"❌ Detection failed: {e}")

def start_web_dashboard():
    """
    Start web dashboard
    """
    print("🌐 Starting web dashboard...")
    
    try:
        run_web_app()
    except KeyboardInterrupt:
        print("\n🛑 Web dashboard stopped by user")
    except Exception as e:
        print(f"❌ Web dashboard failed: {e}")

def run_all():
    """
    Run training, detection, and web dashboard
    """
    print("🎯 Running complete AI-NIDS system...")
    
    # Check if models exist
    config = Config()
    models_exist = (
        os.path.exists(config.ISOLATION_FOREST_MODEL) and 
        os.path.exists(config.LSTM_MODEL) and 
        os.path.exists(config.SCALER_MODEL)
    )
    
    if not models_exist:
        print("📚 Models not found. Training first...")
        if not train_models():
            print("❌ Cannot proceed without trained models")
            return
    
    try:
        # Start detection in a separate thread
        detector = NetworkDetector()
        detection_thread = threading.Thread(target=detector.simulate_detection)
        detection_thread.daemon = True
        detection_thread.start()
        
        print("✅ Detection started in background")
        
        # Start web dashboard (main thread)
        run_web_app()
        
    except KeyboardInterrupt:
        print("\n🛑 System stopped by user")
    except Exception as e:
        print(f"❌ System failed: {e}")

def setup_data():
    """
    Download and prepare data
    """
    print("📥 Setting up data...")
    
    try:
        loader = DataLoader()
        X_train, X_test, y_train, y_test = loader.prepare_data()
        
        print("✅ Data setup completed!")
        print(f"   Training samples: {len(X_train)}")
        print(f"   Test samples: {len(X_test)}")
        print(f"   Features: {X_train.shape[1]}")
        
    except Exception as e:
        print(f"❌ Data setup failed: {e}")

def show_status():
    """
    Show system status
    """
    config = Config()
    
    print("📊 AI-NIDS System Status:")
    print("=" * 40)
    
    # Check models
    print("Models:")
    print(f"  Isolation Forest: {'✅' if os.path.exists(config.ISOLATION_FOREST_MODEL) else '❌'}")
    print(f"  LSTM Model: {'✅' if os.path.exists(config.LSTM_MODEL) else '❌'}")
    print(f"  Scaler: {'✅' if os.path.exists(config.SCALER_MODEL) else '❌'}")
    
    # Check data
    print("\nData:")
    print(f"  Processed Data: {'✅' if os.path.exists(config.PROCESSED_DATA_FILE) else '❌'}")
    print(f"  Raw Data Directory: {'✅' if os.path.exists(config.RAW_DATA_DIR) else '❌'}")
    
    # Check directories
    print("\nDirectories:")
    print(f"  Models Directory: {config.MODELS_DIR}")
    print(f"  Data Directory: {config.DATA_DIR}")
    print(f"  Raw Data Directory: {config.RAW_DATA_DIR}")

def main():
    """
    Main function
    """
    parser = argparse.ArgumentParser(
        description="AI-Powered Network Intrusion Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train          # Train ML models
  python main.py --mode detect         # Start real-time detection
  python main.py --mode web            # Start web dashboard
  python main.py --mode all            # Run complete system
  python main.py --mode setup          # Setup data
  python main.py --mode status         # Show system status

For first time setup:
  1. python main.py --mode setup       # Prepare data
  2. python main.py --mode train       # Train models  
  3. python main.py --mode all         # Run system
        """
    )
    
    parser.add_argument(
        '--mode', 
        choices=['train', 'detect', 'web', 'all', 'setup', 'status'],
        default='all',
        help='Mode to run the system in (default: all)'
    )
    
    parser.add_argument(
        '--interface',
        type=str,
        help='Network interface for packet capture (e.g., eth0, wlan0)'
    )
    
    args = parser.parse_args()
    
    print("🛡️  AI-Powered Network Intrusion Detection System")
    print("=" * 50)
    
    if args.mode == 'train':
        train_models()
    elif args.mode == 'detect':
        start_detection()
    elif args.mode == 'web':
        start_web_dashboard()
    elif args.mode == 'all':
        run_all()
    elif args.mode == 'setup':
        setup_data()
    elif args.mode == 'status':
        show_status()
    
    print("\n👋 Thanks for using AI-NIDS!")

if __name__ == "__main__":
    main()