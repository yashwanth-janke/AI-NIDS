"""
Model training for Isolation Forest and LSTM models
"""
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import seaborn as sns
from config import Config
from data_loader import DataLoader

class ModelTrainer:
    def __init__(self):
        self.config = Config()
        self.isolation_forest = None
        self.lstm_model = None
        
    def train_isolation_forest(self, X_train, y_train):
        """
        Train Isolation Forest for anomaly detection
        """
        print("Training Isolation Forest...")
        
        # Ensure indices are aligned
        X_train = X_train.reset_index(drop=True)
        y_train = y_train.reset_index(drop=True)
        
        # Train on normal data only (unsupervised)
        normal_mask = y_train == 0
        normal_data = X_train[normal_mask]
        print(f"Training on {len(normal_data)} normal samples")
        
        # Check for any remaining data issues
        if normal_data.empty:
            print("Warning: No normal data found! Using all data.")
            normal_data = X_train
        
        self.isolation_forest = IsolationForest(**self.config.ISOLATION_FOREST_PARAMS)
        self.isolation_forest.fit(normal_data)
        
        # Save model
        joblib.dump(self.isolation_forest, self.config.ISOLATION_FOREST_MODEL)
        print("Isolation Forest model saved!")
        
        return self.isolation_forest
    
    def create_sequences(self, X, y, sequence_length):
        """
        Create sequences for LSTM training
        """
        sequences_X, sequences_y = [], []
        
        for i in range(len(X) - sequence_length + 1):
            seq_X = X.iloc[i:(i + sequence_length)].values
            seq_y = y.iloc[i + sequence_length - 1]  # Use the last label in sequence
            sequences_X.append(seq_X)
            sequences_y.append(seq_y)
        
        return np.array(sequences_X), np.array(sequences_y)
    
    def train_lstm(self, X_train, y_train, X_test, y_test):
        """
        Train LSTM model for sequential pattern detection
        """
        print("Training LSTM model...")
        
        seq_length = self.config.LSTM_PARAMS['sequence_length']
        
        # Create sequences
        X_train_seq, y_train_seq = self.create_sequences(X_train, y_train, seq_length)
        X_test_seq, y_test_seq = self.create_sequences(X_test, y_test, seq_length)
        
        print(f"Training sequences: {X_train_seq.shape}")
        print(f"Test sequences: {X_test_seq.shape}")
        
        # Build LSTM model
        model = Sequential([
            LSTM(self.config.LSTM_PARAMS['lstm_units'], 
                 return_sequences=True, 
                 input_shape=(seq_length, X_train.shape[1])),
            Dropout(self.config.LSTM_PARAMS['dropout']),
            LSTM(self.config.LSTM_PARAMS['lstm_units']//2),
            Dropout(self.config.LSTM_PARAMS['dropout']),
            Dense(1, activation='sigmoid')
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        print(model.summary())
        
        # Train model
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_test_seq, y_test_seq),
            epochs=self.config.LSTM_PARAMS['epochs'],
            batch_size=self.config.LSTM_PARAMS['batch_size'],
            verbose=1
        )
        
        # Save model
        model.save(self.config.LSTM_MODEL)
        print("LSTM model saved!")
        
        self.lstm_model = model
        return model, history
    
    def evaluate_isolation_forest(self, X_test, y_test):
        """
        Evaluate Isolation Forest model
        """
        print("Evaluating Isolation Forest...")
        
        if self.isolation_forest is None:
            self.isolation_forest = joblib.load(self.config.ISOLATION_FOREST_MODEL)
        
        # Predict (1 for normal, -1 for anomaly)
        predictions = self.isolation_forest.predict(X_test)
        
        # Convert to binary (1 for anomaly/attack, 0 for normal)
        predictions_binary = (predictions == -1).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions_binary)
        print(f"Isolation Forest Accuracy: {accuracy:.4f}")
        
        print("Classification Report:")
        print(classification_report(y_test, predictions_binary, 
                                  target_names=['Normal', 'Attack']))
        
        return predictions_binary, accuracy
    
    def evaluate_lstm(self, X_test, y_test):
        """
        Evaluate Neural Network model
        """
        print("Evaluating Neural Network...")
        
        if self.lstm_model is None:
            self.lstm_model = tf.keras.models.load_model(self.config.LSTM_MODEL)
        
        # Predict
        predictions = self.lstm_model.predict(X_test, verbose=0)
        predictions_binary = (predictions.flatten() > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions_binary)
        print(f"Neural Network Accuracy: {accuracy:.4f}")
        
        print("Classification Report:")
        print(classification_report(y_test, predictions_binary, 
                                  target_names=['Normal', 'Attack']))
        
        return predictions_binary, accuracy
    
    def ensemble_predict(self, X):
        """
        Ensemble prediction using both models
        """
        # Load models if not loaded
        if self.isolation_forest is None:
            self.isolation_forest = joblib.load(self.config.ISOLATION_FOREST_MODEL)
        
        if self.lstm_model is None:
            self.lstm_model = tf.keras.models.load_model(self.config.LSTM_MODEL)
        
        # Isolation Forest prediction
        if_pred = self.isolation_forest.predict(X)
        if_pred_binary = (if_pred == -1).astype(int)
        
        # Neural Network prediction
        lstm_pred = self.lstm_model.predict(X, verbose=0)
        lstm_pred_binary = (lstm_pred.flatten() > 0.5).astype(int)
        
        # Ensemble (simple voting)
        ensemble_pred = np.maximum(if_pred_binary, lstm_pred_binary)  # Take max (more conservative)
        
        # Return predictions for the last sample if multiple samples
        if len(ensemble_pred) > 1:
            return ensemble_pred[-1], if_pred_binary[-1], lstm_pred_binary[-1]
        else:
            return ensemble_pred[0], if_pred_binary[0], lstm_pred_binary[0].predict(X_test)
        
        # Convert to binary (1 for anomaly/attack, 0 for normal)
        predictions_binary = (predictions == -1).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, predictions_binary)
        print(f"Isolation Forest Accuracy: {accuracy:.4f}")
        
        print("Classification Report:")
        print(classification_report(y_test, predictions_binary, 
                                  target_names=['Normal', 'Attack']))
        
        return predictions_binary, accuracy
    
    def evaluate_lstm(self, X_test, y_test):
        """
        Evaluate LSTM model
        """
        print("Evaluating LSTM...")
        
        if self.lstm_model is None:
            self.lstm_model = tf.keras.models.load_model(self.config.LSTM_MODEL)
        
        seq_length = self.config.LSTM_PARAMS['sequence_length']
        X_test_seq, y_test_seq = self.create_sequences(X_test, y_test, seq_length)
        
        # Predict
        predictions = self.lstm_model.predict(X_test_seq)
        predictions_binary = (predictions.flatten() > 0.5).astype(int)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test_seq, predictions_binary)
        print(f"LSTM Accuracy: {accuracy:.4f}")
        
        print("Classification Report:")
        print(classification_report(y_test_seq, predictions_binary, 
                                  target_names=['Normal', 'Attack']))
        
        return predictions_binary, accuracy
    
    def ensemble_predict(self, X):
        """
        Ensemble prediction using both models
        """
        # Load models if not loaded
        if self.isolation_forest is None:
            self.isolation_forest = joblib.load(self.config.ISOLATION_FOREST_MODEL)
        
        if self.lstm_model is None:
            self.lstm_model = tf.keras.models.load_model(self.config.LSTM_MODEL)
        
        # Isolation Forest prediction
        if_pred = self.isolation_forest.predict(X)
        if_pred_binary = (if_pred == -1).astype(int)
        
        # LSTM prediction (if we have enough samples)
        seq_length = self.config.LSTM_PARAMS['sequence_length']
        if len(X) >= seq_length:
            # Use last sequence for prediction
            X_seq = X.iloc[-seq_length:].values.reshape(1, seq_length, -1)
            lstm_pred = self.lstm_model.predict(X_seq)[0][0]
            lstm_pred_binary = int(lstm_pred > 0.5)
        else:
            lstm_pred_binary = 0  # Default to normal if not enough data
        
        # Ensemble (simple voting)
        ensemble_pred = max(if_pred_binary[-1], lstm_pred_binary)  # Take max (more conservative)
        
        return ensemble_pred, if_pred_binary[-1], lstm_pred_binary
    
    def plot_training_history(self, history):
        """
        Plot Neural Network training history
        """
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(12, 4))
            
            plt.subplot(1, 2, 1)
            plt.plot(history.history['loss'], label='Training Loss')
            plt.plot(history.history['val_loss'], label='Validation Loss')
            plt.title('Model Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            
            plt.subplot(1, 2, 2)
            plt.plot(history.history['accuracy'], label='Training Accuracy')
            plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
            plt.title('Model Accuracy')
            plt.xlabel('Epoch')
            plt.ylabel('Accuracy')
            plt.legend()
            
            plt.tight_layout()
            plt.savefig('training_history.png')
            print("Training history plot saved as 'training_history.png'")
            
        except Exception as e:
            print(f"Could not create plots: {e}")
    
    def train_all_models(self):
        """
        Train all models
        """
        try:
            # Load data
            loader = DataLoader()
            X_train, X_test, y_train, y_test = loader.prepare_data()
            
            # Train Isolation Forest
            self.train_isolation_forest(X_train, y_train)
            if_pred, if_acc = self.evaluate_isolation_forest(X_test, y_test)
            
            # Train Neural Network
            nn_model, history = self.train_lstm(X_train, y_train, X_test, y_test)
            nn_pred, nn_acc = self.evaluate_lstm(X_test, y_test)
            
            # Plot training history
            self.plot_training_history(history)
            
            # Fix shape mismatch for ensemble
            min_len = min(len(if_pred), len(nn_pred), len(y_test))
            if_pred_fixed = if_pred[:min_len]
            nn_pred_fixed = nn_pred[:min_len]
            y_test_fixed = y_test[:min_len]
            
            # Calculate ensemble accuracy
            ensemble_pred = np.maximum(if_pred_fixed, nn_pred_fixed)
            ensemble_acc = accuracy_score(y_test_fixed, ensemble_pred)
            
            print(f"\n✅ Model Performance Summary:")
            print(f"Isolation Forest Accuracy: {if_acc:.4f}")
            print(f"Neural Network Accuracy: {nn_acc:.4f}")
            print(f"Ensemble Accuracy: {ensemble_acc:.4f}")
            
            return {
                'isolation_forest_accuracy': if_acc,
                'lstm_accuracy': nn_acc,
                'average_accuracy': ensemble_acc
            }
            
        except Exception as e:
            print(f"Training error: {e}")
            import traceback
            traceback.print_exc()
            raise e

if __name__ == "__main__":
    trainer = ModelTrainer()
    results = trainer.train_all_models()
    print("Training completed!")