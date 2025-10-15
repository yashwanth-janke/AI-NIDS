#!/usr/bin/env python3
"""
Evaluate already trained models without retraining
"""
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import joblib
import tensorflow as tf
from sklearn.metrics import accuracy_score
from src.config import Config
from src.data_loader import DataLoader

def evaluate_trained_models():
    """
    Evaluate the models that are already trained
    """
    print("🔍 Evaluating trained models...")
    
    config = Config()
    
    # Check if models exist
    if not os.path.exists(config.ISOLATION_FOREST_MODEL):
        print("❌ Isolation Forest model not found!")
        return
    
    if not os.path.exists(config.LSTM_MODEL):
        print("❌ Neural Network model not found!")
        return
    
    # Load test data
    loader = DataLoader()
    _, X_test, _, y_test = loader.prepare_data()
    
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")
    
    # Load models
    print("Loading models...")
    iso_forest = joblib.load(config.ISOLATION_FOREST_MODEL)
    nn_model = tf.keras.models.load_model(config.LSTM_MODEL)
    
    # Isolation Forest predictions
    print("Getting Isolation Forest predictions...")
    if_pred = iso_forest.predict(X_test)
    if_pred_binary = (if_pred == -1).astype(int)
    if_acc = accuracy_score(y_test, if_pred_binary)
    
    # Neural Network predictions
    print("Getting Neural Network predictions...")
    nn_pred = nn_model.predict(X_test, verbose=0)
    nn_pred_binary = (nn_pred.flatten() > 0.5).astype(int)
    nn_acc = accuracy_score(y_test, nn_pred_binary)
    
    # Ensemble prediction (fix shape issues)
    min_len = min(len(if_pred_binary), len(nn_pred_binary), len(y_test))
    ensemble_pred = np.maximum(if_pred_binary[:min_len], nn_pred_binary[:min_len])
    ensemble_acc = accuracy_score(y_test[:min_len], ensemble_pred)
    
    # Print results
    print(f"\n🎯 Final Model Performance:")
    print(f"=" * 40)
    print(f"Isolation Forest Accuracy: {if_acc:.1%}")
    print(f"Neural Network Accuracy:   {nn_acc:.1%}")
    print(f"Ensemble Accuracy:         {ensemble_acc:.1%}")
    print(f"=" * 40)
    
    print(f"\n✅ Models are ready for deployment!")
    print(f"🚀 You can now run: python main.py --mode web")
    
    return {
        'isolation_forest_accuracy': if_acc,
        'neural_network_accuracy': nn_acc,
        'ensemble_accuracy': ensemble_acc
    }

if __name__ == "__main__":
    evaluate_trained_models()