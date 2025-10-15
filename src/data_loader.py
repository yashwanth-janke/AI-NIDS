"""
Data loading and preprocessing for CICIDS-2017 dataset
"""
import pandas as pd
import numpy as np
import os
import glob
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib
from config import Config

class DataLoader:
    def __init__(self):
        self.config = Config()
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
    def load_cicids_data(self, sample_size=50000):
        """
        Load CICIDS-2017 dataset from CSV files
        """
        print("Loading CICIDS-2017 dataset...")
        
        # Find all CSV files in raw data directory
        csv_files = glob.glob(os.path.join(self.config.RAW_DATA_DIR, "*.csv"))
        
        if not csv_files:
            print("No CSV files found in raw data directory!")
            print(f"Please download CICIDS-2017 dataset and place CSV files in: {self.config.RAW_DATA_DIR}")
            return self.create_synthetic_data(sample_size)
        
        dataframes = []
        for file in csv_files:
            try:
                df = pd.read_csv(file, encoding='utf-8')
                dataframes.append(df)
                print(f"Loaded {file}: {len(df)} records")
            except Exception as e:
                print(f"Error loading {file}: {e}")
                continue
        
        if not dataframes:
            print("No valid CSV files found! Creating synthetic data...")
            return self.create_synthetic_data(sample_size)
        
        # Combine all dataframes
        combined_df = pd.concat(dataframes, ignore_index=True)
        
        # Sample data if too large
        if len(combined_df) > sample_size:
            combined_df = combined_df.sample(n=sample_size, random_state=42)
            
        print(f"Total records loaded: {len(combined_df)}")
        return combined_df
    
    def create_synthetic_data(self, size=10000):
        """
        Create synthetic network flow data for testing
        """
        print(f"Creating synthetic dataset with {size} samples...")
        
        np.random.seed(42)
        
        # Generate synthetic features
        data = {}
        for feature in self.config.FEATURE_COLUMNS:
            if 'Duration' in feature:
                data[feature] = np.random.exponential(1000, size)
            elif 'Packets' in feature:
                data[feature] = np.random.poisson(10, size)
            elif 'Length' in feature:
                data[feature] = np.random.normal(500, 100, size)
            elif 'Bytes/s' in feature or 'Packets/s' in feature:
                data[feature] = np.random.exponential(1000, size)
            elif 'IAT' in feature:
                data[feature] = np.random.exponential(100, size)
            elif 'Flags' in feature:
                data[feature] = np.random.binomial(5, 0.1, size)
            elif 'Header Length' in feature:
                data[feature] = np.random.normal(20, 5, size)
            else:
                data[feature] = np.random.normal(100, 50, size)
        
        # Create labels (90% normal, 10% attack)
        labels = np.random.choice(['BENIGN', 'ATTACK'], size=size, p=[0.9, 0.1])
        data['Label'] = labels
        
        df = pd.DataFrame(data)
        
        # Add some correlation for attacks
        attack_mask = df['Label'] == 'ATTACK'
        df.loc[attack_mask, 'Flow Bytes/s'] *= 5  # Attacks have higher bytes/s
        df.loc[attack_mask, 'Total Fwd Packets'] *= 3  # More packets
        
        print("Synthetic data created successfully!")
        return df
    
    def preprocess_data(self, df):
        """
        Preprocess the dataset
        """
        print("Preprocessing data...")
        
        # Handle infinite and NaN values
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.fillna(0)
        
        # Find label column (could be 'Label' or other variations)
        label_col = None
        possible_label_cols = ['Label', ' Label', 'class', 'Class', 'attack_cat']
        for col in possible_label_cols:
            if col in df.columns:
                label_col = col
                break
        
        if label_col is None:
            print("Warning: No label column found! Using last column as label.")
            label_col = df.columns[-1]
        
        # Separate features and labels
        available_features = [col for col in self.config.FEATURE_COLUMNS if col in df.columns]
        if not available_features:
            print("Warning: No predefined features found! Using all numeric columns.")
            available_features = df.select_dtypes(include=[np.number]).columns.tolist()
            if label_col in available_features:
                available_features.remove(label_col)
        
        X = df[available_features].copy()
        y = df[label_col].copy()
        
        # Convert labels to binary (Normal=0, Attack=1)
        y_binary = (y != 'BENIGN') & (y.str.upper() != 'NORMAL')
        y_binary = y_binary.astype(int)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = pd.DataFrame(X_scaled, columns=available_features)
        
        print(f"Features shape: {X_scaled.shape}")
        print(f"Labels distribution: Normal={sum(y_binary==0)}, Attack={sum(y_binary==1)}")
        
        return X_scaled, y_binary, available_features
    
    def save_processed_data(self, X, y, feature_names):
        """
        Save processed data and models
        """
        # Save processed data
        processed_df = X.copy()
        processed_df['Label'] = y
        processed_df.to_csv(self.config.PROCESSED_DATA_FILE, index=False)
        
        # Save scaler
        joblib.dump(self.scaler, self.config.SCALER_MODEL)
        
        # Save feature names
        feature_file = os.path.join(self.config.MODELS_DIR, 'feature_names.pkl')
        joblib.dump(feature_names, feature_file)
        
        print("Processed data and scaler saved successfully!")
    
    def load_processed_data(self):
        """
        Load previously processed data
        """
        if os.path.exists(self.config.PROCESSED_DATA_FILE):
            df = pd.read_csv(self.config.PROCESSED_DATA_FILE)
            X = df.drop('Label', axis=1)
            y = df['Label']
            return X, y
        return None, None
    
    def prepare_data(self, test_size=0.2):
        """
        Main method to prepare data for training
        """
        # Try to load processed data first
        X, y = self.load_processed_data()
        
        if X is None:
            # Load and process raw data
            raw_data = self.load_cicids_data()
            X, y, feature_names = self.preprocess_data(raw_data)
            self.save_processed_data(X, y, feature_names)
        
        # Ensure indices are aligned
        X = X.reset_index(drop=True)
        y = y.reset_index(drop=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Reset indices again after split
        X_train = X_train.reset_index(drop=True)
        X_test = X_test.reset_index(drop=True) 
        y_train = y_train.reset_index(drop=True)
        y_test = y_test.reset_index(drop=True)
        
        print(f"Training set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    loader = DataLoader()
    X_train, X_test, y_train, y_test = loader.prepare_data()
    print("Data preparation completed!")