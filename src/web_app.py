"""
Flask web application for AI-NIDS dashboard
"""
from flask import Flask, render_template, jsonify, request
import threading
import json
from datetime import datetime
from config import Config
from detector import NetworkDetector

app = Flask(__name__, template_folder='../templates', static_folder='../static')
config = Config()

# Global detector instance
detector = None
detection_thread = None

@app.route('/')
def dashboard():
    """
    Main dashboard page
    """
    return render_template('dashboard.html')

@app.route('/api/stats')
def get_stats():
    """
    Get current detection statistics
    """
    global detector
    if detector:
        stats = detector.get_stats()
        return jsonify(stats)
    return jsonify({
        'total_packets': 0,
        'total_flows': 0,
        'total_alerts': 0,
        'normal_flows': 0,
        'attack_flows': 0
    })

@app.route('/api/alerts')
def get_alerts():
    """
    Get recent alerts
    """
    global detector
    if detector:
        alerts = detector.get_recent_alerts(limit=20)
        # Convert datetime objects to strings for JSON serialization
        for alert in alerts:
            alert['timestamp'] = alert['timestamp'].strftime('%Y-%m-%d %H:%M:%S')
        return jsonify(alerts)
    return jsonify([])

@app.route('/api/flows')
def get_flows():
    """
    Get recent network flows
    """
    global detector
    if detector:
        flows = detector.get_recent_flows(limit=30)
        # Convert datetime objects and prepare for JSON
        formatted_flows = []
        for flow in flows:
            formatted_flow = {
                'timestamp': flow['timestamp'].strftime('%H:%M:%S'),
                'prediction': flow['prediction'],
                'if_prediction': flow['if_prediction'],
                'lstm_prediction': flow['lstm_prediction'],
                'bytes_per_sec': flow['flow_features'].get('Flow Bytes/s', 0),
                'packets_per_sec': flow['flow_features'].get('Flow Packets/s', 0)
            }
            formatted_flows.append(formatted_flow)
        return jsonify(formatted_flows)
    return jsonify([])

@app.route('/api/flow_chart_data')
def get_flow_chart_data():
    """
    Get data for flow charts
    """
    global detector
    if detector:
        flows = detector.get_recent_flows(limit=50)
        
        timestamps = []
        normal_flows = []
        attack_flows = []
        
        # Group flows by minute
        flow_counts = {}
        for flow in flows:
            minute_key = flow['timestamp'].strftime('%H:%M')
            if minute_key not in flow_counts:
                flow_counts[minute_key] = {'normal': 0, 'attack': 0}
            
            if flow['prediction'] == 1:
                flow_counts[minute_key]['attack'] += 1
            else:
                flow_counts[minute_key]['normal'] += 1
        
        # Sort by time and prepare data
        sorted_times = sorted(flow_counts.keys())
        for time_key in sorted_times[-10:]:  # Last 10 minutes
            timestamps.append(time_key)
            normal_flows.append(flow_counts[time_key]['normal'])
            attack_flows.append(flow_counts[time_key]['attack'])
        
        return jsonify({
            'timestamps': timestamps,
            'normal_flows': normal_flows,
            'attack_flows': attack_flows
        })
    
    return jsonify({
        'timestamps': [],
        'normal_flows': [],
        'attack_flows': []
    })

@app.route('/api/start_detection', methods=['POST'])
def start_detection():
    """
    Start network detection
    """
    global detector, detection_thread
    
    try:
        if detector is None:
            detector = NetworkDetector()
        
        # Set the detector to running state
        detector.is_running = True
        
        if detection_thread is None or not detection_thread.is_alive():
            detection_thread = threading.Thread(target=detector.simulate_detection)
            detection_thread.daemon = True
            detection_thread.start()
            
        return jsonify({'status': 'success', 'message': 'Detection started'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/stop_detection', methods=['POST'])
def stop_detection():
    """
    Stop network detection
    """
    global detector
    
    try:
        if detector:
            detector.stop_detection()
        return jsonify({'status': 'success', 'message': 'Detection stopped'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/model_info')
def get_model_info():
    """
    Get model information
    """
    import os
    
    model_info = {
        'isolation_forest_exists': os.path.exists(config.ISOLATION_FOREST_MODEL),
        'lstm_model_exists': os.path.exists(config.LSTM_MODEL),
        'scaler_exists': os.path.exists(config.SCALER_MODEL),
        'processed_data_exists': os.path.exists(config.PROCESSED_DATA_FILE)
    }
    
    return jsonify(model_info)

def run_web_app():
    """
    Run the Flask web application
    """
    print(f"Starting web dashboard at http://{config.FLASK_HOST}:{config.FLASK_PORT}")
    app.run(
        host=config.FLASK_HOST,
        port=config.FLASK_PORT,
        debug=config.FLASK_DEBUG,
        threaded=True
    )

if __name__ == "__main__":
    run_web_app()