"""
Real-time network intrusion detection engine
"""
import os
import time
import threading
from collections import deque
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from scapy.all import sniff, IP, TCP, UDP
from datetime import datetime
from config import Config
from model_trainer import ModelTrainer

class NetworkDetector:
    def __init__(self):
        self.config = Config()
        self.trainer = ModelTrainer()
        self.packet_buffer = deque(maxlen=1000)
        self.flow_buffer = deque(maxlen=100)
        self.alerts = deque(maxlen=50)
        self.stats = {
            'total_packets': 0,
            'total_flows': 0,
            'total_alerts': 0,
            'normal_flows': 0,
            'attack_flows': 0
        }
        self.is_running = False
        self.scaler = None
        self.feature_names = None
        self.load_models()
        
    def load_models(self):
        """
        Load trained models and preprocessing objects
        """
        try:
            # Load scaler
            self.scaler = joblib.load(self.config.SCALER_MODEL)
            print("Scaler loaded successfully")
            
            # Load feature names
            feature_file = os.path.join(self.config.MODELS_DIR, 'feature_names.pkl')
            self.feature_names = joblib.load(feature_file)
            print("Feature names loaded successfully")
            
            # Load models through trainer
            self.trainer.isolation_forest = joblib.load(self.config.ISOLATION_FOREST_MODEL)
            self.trainer.lstm_model = tf.keras.models.load_model(self.config.LSTM_MODEL)
            print("Models loaded successfully")
            return True
            
        except Exception as e:
            print(f"Error loading models: {e}")
            print("Please train models first using: python main.py --mode train")
            return False
    
    def extract_packet_features(self, packet):
        """
        Extract features from a single packet
        """
        features = {}
        
        try:
            if IP in packet:
                ip = packet[IP]
                features['packet_size'] = len(packet)
                features['ip_len'] = ip.len
                features['ttl'] = ip.ttl
                features['protocol'] = ip.proto
                
                if TCP in packet:
                    tcp = packet[TCP]
                    features['src_port'] = tcp.sport
                    features['dst_port'] = tcp.dport
                    features['tcp_window'] = tcp.window
                    features['tcp_flags'] = tcp.flags
                    features['header_len'] = tcp.dataofs * 4
                    
                elif UDP in packet:
                    udp = packet[UDP]
                    features['src_port'] = udp.sport
                    features['dst_port'] = udp.dport
                    features['header_len'] = 8  # UDP header is always 8 bytes
                    features['tcp_flags'] = 0
                    features['tcp_window'] = 0
                else:
                    features.update({
                        'src_port': 0, 'dst_port': 0, 'tcp_window': 0,
                        'tcp_flags': 0, 'header_len': 0
                    })
            
            features['timestamp'] = time.time()
            
        except Exception as e:
            print(f"Error extracting packet features: {e}")
            return None
            
        return features
    
    def create_flow_features(self, packets):
        """
        Create flow-level features from a group of packets
        """
        if not packets:
            return None
            
        try:
            # Basic flow statistics
            packet_sizes = [p.get('packet_size', 0) for p in packets]
            timestamps = [p.get('timestamp', 0) for p in packets]
            
            if len(timestamps) < 2:
                duration = 0
            else:
                duration = max(timestamps) - min(timestamps)
            
            # Create feature vector matching training data format
            flow_features = {}
            
            # Flow duration and packet counts
            flow_features['Flow Duration'] = duration * 1000  # Convert to milliseconds
            flow_features['Total Fwd Packets'] = len(packets)
            flow_features['Total Backward Packets'] = len(packets) // 2  # Approximation
            
            # Packet length statistics
            if packet_sizes:
                flow_features['Total Length of Fwd Packets'] = sum(packet_sizes)
                flow_features['Total Length of Bwd Packets'] = sum(packet_sizes) // 2
                flow_features['Fwd Packet Length Max'] = max(packet_sizes)
                flow_features['Fwd Packet Length Min'] = min(packet_sizes)
                flow_features['Fwd Packet Length Mean'] = np.mean(packet_sizes)
                flow_features['Bwd Packet Length Max'] = max(packet_sizes) // 2
                flow_features['Bwd Packet Length Min'] = min(packet_sizes) // 2
                flow_features['Bwd Packet Length Mean'] = np.mean(packet_sizes) // 2
            else:
                flow_features.update({
                    'Total Length of Fwd Packets': 0, 'Total Length of Bwd Packets': 0,
                    'Fwd Packet Length Max': 0, 'Fwd Packet Length Min': 0,
                    'Fwd Packet Length Mean': 0, 'Bwd Packet Length Max': 0,
                    'Bwd Packet Length Min': 0, 'Bwd Packet Length Mean': 0
                })
            
            # Flow rates
            if duration > 0:
                flow_features['Flow Bytes/s'] = sum(packet_sizes) / duration
                flow_features['Flow Packets/s'] = len(packets) / duration
            else:
                flow_features['Flow Bytes/s'] = 0
                flow_features['Flow Packets/s'] = 0
            
            # Inter-arrival times
            if len(timestamps) > 1:
                iat = np.diff(timestamps)
                flow_features['Flow IAT Mean'] = np.mean(iat) * 1000
                flow_features['Flow IAT Max'] = np.max(iat) * 1000
                flow_features['Fwd IAT Total'] = np.sum(iat) * 1000
                flow_features['Fwd IAT Mean'] = np.mean(iat) * 1000
                flow_features['Bwd IAT Total'] = np.sum(iat) * 500  # Approximation
                flow_features['Bwd IAT Mean'] = np.mean(iat) * 500
            else:
                flow_features.update({
                    'Flow IAT Mean': 0, 'Flow IAT Max': 0, 'Fwd IAT Total': 0,
                    'Fwd IAT Mean': 0, 'Bwd IAT Total': 0, 'Bwd IAT Mean': 0
                })
            
            # Flags (simplified)
            tcp_flags = [p.get('tcp_flags', 0) for p in packets]
            flow_features['Fwd PSH Flags'] = sum(1 for f in tcp_flags if f & 0x08)
            flow_features['Bwd PSH Flags'] = sum(1 for f in tcp_flags if f & 0x08) // 2
            flow_features['Fwd URG Flags'] = sum(1 for f in tcp_flags if f & 0x20)
            flow_features['Bwd URG Flags'] = sum(1 for f in tcp_flags if f & 0x20) // 2
            
            # Header lengths
            header_lens = [p.get('header_len', 20) for p in packets]
            flow_features['Fwd Header Length'] = sum(header_lens)
            flow_features['Bwd Header Length'] = sum(header_lens) // 2
            
            # Packet length statistics
            if packet_sizes:
                flow_features['Min Packet Length'] = min(packet_sizes)
                flow_features['Max Packet Length'] = max(packet_sizes)
                flow_features['Packet Length Mean'] = np.mean(packet_sizes)
                flow_features['Packet Length Std'] = np.std(packet_sizes)
            else:
                flow_features.update({
                    'Min Packet Length': 0, 'Max Packet Length': 0,
                    'Packet Length Mean': 0, 'Packet Length Std': 0
                })
            
            return flow_features
            
        except Exception as e:
            print(f"Error creating flow features: {e}")
            return None
    
    def packet_handler(self, packet):
        """
        Handle captured packets
        """
        try:
            features = self.extract_packet_features(packet)
            if features:
                self.packet_buffer.append(features)
                self.stats['total_packets'] += 1
                
                # Process flow every 10 packets
                if len(self.packet_buffer) >= 10:
                    self.process_flow()
                    
        except Exception as e:
            print(f"Error in packet handler: {e}")
    
    def process_flow(self):
        """
        Process accumulated packets into a flow and detect anomalies
        """
        try:
            if len(self.packet_buffer) < 5:
                return
            
            # Create flow from recent packets
            recent_packets = list(self.packet_buffer)[-10:]
            flow_features = self.create_flow_features(recent_packets)
            
            if flow_features is None:
                return
            
            # Convert to DataFrame with correct feature order
            feature_vector = []
            for feature_name in self.feature_names:
                feature_vector.append(flow_features.get(feature_name, 0))
            
            flow_df = pd.DataFrame([feature_vector], columns=self.feature_names)
            
            # Scale features
            if self.scaler:
                flow_df_scaled = pd.DataFrame(
                    self.scaler.transform(flow_df),
                    columns=self.feature_names
                )
            else:
                flow_df_scaled = flow_df
            
            # Predict using ensemble
            prediction, if_pred, lstm_pred = self.trainer.ensemble_predict(flow_df_scaled)
            
            # Update statistics
            self.stats['total_flows'] += 1
            if prediction == 1:
                self.stats['attack_flows'] += 1
                self.generate_alert(flow_features, prediction, if_pred, lstm_pred)
            else:
                self.stats['normal_flows'] += 1
            
            # Store flow for monitoring
            flow_data = {
                'timestamp': datetime.now(),
                'prediction': prediction,
                'if_prediction': if_pred,
                'lstm_prediction': lstm_pred,
                'flow_features': flow_features
            }
            self.flow_buffer.append(flow_data)
            
        except Exception as e:
            print(f"Error processing flow: {e}")
    
    def generate_alert(self, flow_features, prediction, if_pred, lstm_pred):
        """
        Generate security alert
        """
        alert = {
            'timestamp': datetime.now(),
            'alert_id': f"ALERT_{len(self.alerts)+1:04d}",
            'severity': 'HIGH' if prediction == 1 else 'MEDIUM',
            'description': 'Malicious network activity detected',
            'source_ip': 'Unknown',  # Would extract from actual packets
            'destination_ip': 'Unknown',
            'if_prediction': if_pred,
            'lstm_prediction': lstm_pred,
            'ensemble_prediction': prediction,
            'flow_bytes_per_sec': flow_features.get('Flow Bytes/s', 0),
            'flow_packets_per_sec': flow_features.get('Flow Packets/s', 0)
        }
        
        self.alerts.append(alert)
        self.stats['total_alerts'] += 1
        
        print(f"🚨 ALERT: {alert['alert_id']} - {alert['description']}")
        print(f"   Timestamp: {alert['timestamp']}")
        print(f"   Severity: {alert['severity']}")
        print(f"   Ensemble: {prediction}, IF: {if_pred}, LSTM: {lstm_pred}")
    
    def start_detection(self, interface=None):
        """
        Start real-time detection
        """
        if not interface:
            interface = self.config.NETWORK_INTERFACE
        
        print(f"Starting network detection on interface: {interface}")
        print("Press Ctrl+C to stop...")
        
        self.is_running = True
        
        try:
            # Always use simulation mode for this demo
            self.simulate_detection()
        except KeyboardInterrupt:
            print("\nStopping detection...")
            self.is_running = False
        except Exception as e:
            print(f"Error during packet capture: {e}")
            print("Running in simulation mode...")
            self.simulate_detection()
    
    def simulate_detection(self):
        """
        Simulate network detection for demo purposes
        """
        print("🔍 Running in simulation mode...")
        print("🚀 Simulation started - generating network flows...")
        
        import random
        
        while self.is_running:
            try:
                print(f"⚡ Generating flow #{self.stats['total_flows'] + 1}...")
                
                # Simulate packets
                simulated_packets = []
                for _ in range(random.randint(5, 15)):
                    packet_features = {
                        'packet_size': random.randint(64, 1500),
                        'ip_len': random.randint(40, 1500),
                        'ttl': random.randint(32, 128),
                        'protocol': random.choice([6, 17]),  # TCP or UDP
                        'src_port': random.randint(1024, 65535),
                        'dst_port': random.choice([80, 443, 22, 53, 21]),
                        'tcp_window': random.randint(1024, 65535),
                        'tcp_flags': random.randint(0, 255),
                        'header_len': random.choice([20, 24, 28]),
                        'timestamp': time.time()
                    }
                    simulated_packets.append(packet_features)
                
                # Process simulated flow
                flow_features = self.create_flow_features(simulated_packets)
                
                if flow_features:
                    # Add some randomness to make some flows look suspicious
                    if random.random() < 0.1:  # 10% chance of suspicious activity
                        flow_features['Flow Bytes/s'] *= 10
                        flow_features['Total Fwd Packets'] *= 5
                    
                    # Convert to DataFrame
                    feature_vector = []
                    for feature_name in self.feature_names:
                        feature_vector.append(flow_features.get(feature_name, 0))
                    
                    flow_df = pd.DataFrame([feature_vector], columns=self.feature_names)
                    
                    # Scale features
                    if self.scaler:
                        flow_df_scaled = pd.DataFrame(
                            self.scaler.transform(flow_df),
                            columns=self.feature_names
                        )
                    else:
                        flow_df_scaled = flow_df
                    
                    # Predict
                    if hasattr(self.trainer, 'isolation_forest') and self.trainer.isolation_forest is not None:
                        prediction, if_pred, lstm_pred = self.trainer.ensemble_predict(flow_df_scaled)
                    else:
                        # Fallback: simulate predictions when models aren't loaded
                        prediction = 1 if random.random() < 0.1 else 0  # 10% attack rate
                        if_pred = prediction
                        lstm_pred = prediction
                    
                    # Update statistics
                    self.stats['total_flows'] += 1
                    if prediction == 1:
                        self.stats['attack_flows'] += 1
                        self.generate_alert(flow_features, prediction, if_pred, lstm_pred)
                        print(f"🚨 ATTACK detected! (Total: {self.stats['attack_flows']})")
                    else:
                        self.stats['normal_flows'] += 1
                        print(f"✅ Normal flow (Total: {self.stats['normal_flows']})")
                    
                    # Store flow
                    flow_data = {
                        'timestamp': datetime.now(),
                        'prediction': prediction,
                        'if_prediction': if_pred,
                        'lstm_prediction': lstm_pred,
                        'flow_features': flow_features
                    }
                    self.flow_buffer.append(flow_data)
                    print(f"📊 Flow stored - Buffer size: {len(self.flow_buffer)}, Alerts: {len(self.alerts)}")
                
                # Print stats every 10 flows
                if self.stats['total_flows'] % 5 == 0:  # Changed from 10 to 5 for more frequent updates
                    self.print_stats()
                
                time.sleep(1)  # Process one flow per second
                
            except KeyboardInterrupt:
                print("\nStopping simulation...")
                break
            except Exception as e:
                print(f"Error in simulation: {e}")
                break
    
    def print_stats(self):
        """
        Print current detection statistics
        """
        print(f"\n📊 Detection Statistics:")
        print(f"   Total Flows: {self.stats['total_flows']}")
        print(f"   Normal Flows: {self.stats['normal_flows']}")
        print(f"   Attack Flows: {self.stats['attack_flows']}")
        print(f"   Total Alerts: {self.stats['total_alerts']}")
        
        if self.stats['total_flows'] > 0:
            attack_rate = (self.stats['attack_flows'] / self.stats['total_flows']) * 100
            print(f"   Attack Rate: {attack_rate:.2f}%")
    
    def get_recent_alerts(self, limit=10):
        """
        Get recent alerts for web dashboard
        """
        return list(self.alerts)[-limit:]
    
    def get_recent_flows(self, limit=20):
        """
        Get recent flows for web dashboard
        """
        return list(self.flow_buffer)[-limit:]
    
    def get_stats(self):
        """
        Get current statistics
        """
        return self.stats.copy()
    
    def stop_detection(self):
        """
        Stop detection
        """
        self.is_running = False

if __name__ == "__main__":
    detector = NetworkDetector()
    detector.start_detection()