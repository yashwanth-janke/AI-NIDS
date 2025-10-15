"""
Configuration file for AI-NIDS
"""
import os

class Config:
    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    MODELS_DIR = os.path.join(DATA_DIR, 'models')
    
    # Create directories if they don't exist
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    # Model parameters
    ISOLATION_FOREST_PARAMS = {
        'contamination': 0.1,
        'n_estimators': 100,
        'random_state': 42
    }
    
    LSTM_PARAMS = {
        'sequence_length': 10,
        'lstm_units': 50,
        'dropout': 0.2,
        'epochs': 5,
        'batch_size': 32
    }
    
    # Feature columns (subset of CICIDS-2017 features)
    FEATURE_COLUMNS = [
        'Flow Duration', 'Total Fwd Packets', 'Total Backward Packets',
        'Total Length of Fwd Packets', 'Total Length of Bwd Packets',
        'Fwd Packet Length Max', 'Fwd Packet Length Min', 'Fwd Packet Length Mean',
        'Bwd Packet Length Max', 'Bwd Packet Length Min', 'Bwd Packet Length Mean',
        'Flow Bytes/s', 'Flow Packets/s', 'Flow IAT Mean', 'Flow IAT Max',
        'Fwd IAT Total', 'Fwd IAT Mean', 'Bwd IAT Total', 'Bwd IAT Mean',
        'Fwd PSH Flags', 'Bwd PSH Flags', 'Fwd URG Flags', 'Bwd URG Flags',
        'Fwd Header Length', 'Bwd Header Length', 'Min Packet Length',
        'Max Packet Length', 'Packet Length Mean', 'Packet Length Std'
    ]
    
    # Network interface (change based on your system)
    NETWORK_INTERFACE = 'eth0'  # Use 'wlan0' for WiFi, 'eth0' for Ethernet
    
    # Detection thresholds
    ANOMALY_THRESHOLD = 0.5
    ALERT_THRESHOLD = 0.7
    
    # Web app settings
    FLASK_HOST = '127.0.0.1'
    FLASK_PORT = 5000
    FLASK_DEBUG = True
    
    # File paths
    ISOLATION_FOREST_MODEL = os.path.join(MODELS_DIR, 'isolation_forest.pkl')
    LSTM_MODEL = os.path.join(MODELS_DIR, 'lstm_model.h5')
    SCALER_MODEL = os.path.join(MODELS_DIR, 'scaler.pkl')
    PROCESSED_DATA_FILE = os.path.join(PROCESSED_DATA_DIR, 'processed_data.csv')