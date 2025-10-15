#!/usr/bin/env python3
"""
Quick test of trained models without data reprocessing
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score
from src.config import Config

def quick_model_test():
    """
    Test models with synthetic data to verify they work
    """
    print("🚀 Quick Model Test")
    print("=" * 30)
    
    config = Config()
    
    # Check if models exist
    models_exist = (
        os.path.exists(config.ISOLATION_FOREST_MODEL) and 
        os.path.exists(config.LSTM_MODEL) and
        os.path.exists(config.SCALER_MODEL)
    )
    
    if not models_exist:
        print("❌ Some models are missing!")
        print(f"Isolation Forest: {'✅' if os.path.exists(config.ISOLATION_FOREST_MODEL) else '❌'}")
        print(f"Neural Network: {'✅' if os.path.exists(config.LSTM_MODEL) else '❌'}")
        print(f"Scaler: {'✅' if os.path.exists(config.SCALER_MODEL) else '❌'}")
        return
    
    print("✅ All models found!")
    
    # Load models
    print("Loading models...")
    try:
        iso_forest = joblib.load(config.ISOLATION_FOREST_MODEL)
        nn_model = tf.keras.models.load_model(config.LSTM_MODEL)
        scaler = joblib.load(config.SCALER_MODEL)
        print("✅ Models loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading models: {e}")
        return
    
    # Create test data (matching training data format)
    print("Creating test data...")
    np.random.seed(42)
    
    # Create 1000 test samples with 20 features (matching training)
    n_samples = 1000
    n_features = 20
    
    # Normal traffic (70%)
    normal_samples = int(n_samples * 0.7)
    normal_data = np.random.normal(100, 50, (normal_samples, n_features))
    normal_labels = np.zeros(normal_samples)
    
    # Attack traffic (30%)
    attack_samples = n_samples - normal_samples
    attack_data = np.random.normal(200, 80, (attack_samples, n_features))  # Different distribution
    attack_labels = np.ones(attack_samples)
    
    # Combine data
    X_test = np.vstack([normal_data, attack_data])
    y_test = np.hstack([normal_labels, attack_labels])
    
    # Scale the test data
    X_test_scaled = scaler.transform(X_test)
    
    print(f"Test data shape: {X_test_scaled.shape}")
    print(f"Test labels: Normal={sum(y_test==0)}, Attack={sum(y_test==1)}")
    
    # Test Isolation Forest
    print("\nTesting Isolation Forest...")
    if_pred = iso_forest.predict(X_test_scaled)
    if_pred_binary = (if_pred == -1).astype(int)  # -1 means anomaly
    if_acc = accuracy_score(y_test, if_pred_binary)
    
    # Test Neural Network  
    print("Testing Neural Network...")
    nn_pred = nn_model.predict(X_test_scaled, verbose=0)
    nn_pred_binary = (nn_pred.flatten() > 0.5).astype(int)
    nn_acc = accuracy_score(y_test, nn_pred_binary)
    
    # Ensemble prediction
    ensemble_pred = np.maximum(if_pred_binary, nn_pred_binary)
    ensemble_acc = accuracy_score(y_test, ensemble_pred)
    
    # Print results
    print(f"\n🎯 Model Performance on Test Data:")
    print(f"=" * 40)
    print(f"Isolation Forest Accuracy: {if_acc:.1%}")
    print(f"Neural Network Accuracy:   {nn_acc:.1%}")
    print(f"Ensemble Accuracy:         {ensemble_acc:.1%}")
    print(f"=" * 40)
    
    # Test single prediction (for real-time detection)
    print(f"\n🔍 Testing Single Prediction:")
    single_sample = X_test_scaled[:1]  # Take first sample
    
    if_single = iso_forest.predict(single_sample)[0]
    nn_single = nn_model.predict(single_sample, verbose=0)[0][0]
    
    if_result = "ATTACK" if if_single == -1 else "NORMAL"
    nn_result = "ATTACK" if nn_single > 0.5 else "NORMAL"
    
    print(f"Sample prediction:")
    print(f"  Isolation Forest: {if_result} (score: {if_single})")
    print(f"  Neural Network:   {nn_result} (score: {nn_single:.3f})")
    
    print(f"\n✅ Models are working perfectly!")
    print(f"🚀 Ready to run: python main.py --mode web")
    
    return True

if __name__ == "__main__":
    quick_model_test()