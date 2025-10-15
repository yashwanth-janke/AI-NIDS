# AI-Powered Network Intrusion Detection System (AI-NIDS)

A comprehensive network intrusion detection system using machine learning and deep learning techniques to detect cyber attacks in real-time.

## Features

- **Real-time Network Monitoring**: Captures and analyzes network traffic
- **Machine Learning Detection**: Uses Isolation Forest for anomaly detection
- **Deep Learning Analysis**: LSTM neural networks for sequence-based attack detection
- **Web Dashboard**: Interactive real-time monitoring interface
- **Multiple Detection Modes**: Training, detection, and web interface modes

## Architecture

- **Data Processing**: Extracts features from network packets
- **ML Models**: Ensemble of Isolation Forest and LSTM models
- **Web Interface**: Flask-based dashboard with real-time updates
- **Alert System**: Automated threat detection and notification

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yashwanth-janke/AI-NIDS.git
cd AI-NIDS
```

2. Create and activate virtual environment:
```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

This project uses the CICIDS-2017 dataset. Download the following files and place them in `data/raw/`:

- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`
- `Monday-WorkingHours.pcap_ISCX.csv`
- `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv`

Download from: [CICIDS-2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html)

## Usage

### Train Models
```bash
python main.py --mode train
```

### Start Detection
```bash
python main.py --mode detect
```

### Launch Web Dashboard
```bash
python main.py --mode web
```

### Run Complete System
```bash
python main.py --mode all
```

## Web Dashboard

Access the dashboard at `http://localhost:5000` to view:
- Real-time network statistics
- Attack detection alerts
- Network flow analysis
- Interactive charts and graphs

## Project Structure

```
AI-NIDS/
├── src/
│   ├── config.py          # Configuration settings
│   ├── data_loader.py     # Dataset loading and preprocessing
│   ├── feature_extractor.py  # Network feature extraction
│   ├── model_trainer.py   # ML model training
│   ├── detector.py        # Real-time detection engine
│   └── web_app.py         # Flask web application
├── static/
│   ├── dashboard.js       # Frontend JavaScript
│   └── style.css          # Web styling
├── templates/
│   └── dashboard.html     # Web dashboard template
├── data/
│   ├── raw/              # Raw dataset files (not included)
│   ├── processed/        # Processed data
│   └── models/           # Trained models
├── main.py               # Main application entry point
└── requirements.txt      # Python dependencies
```

## Technologies Used

- **Python**: Core programming language
- **TensorFlow/Keras**: Deep learning framework
- **Scikit-learn**: Machine learning library
- **Flask**: Web framework
- **Pandas/NumPy**: Data processing
- **Scapy**: Network packet processing
- **Chart.js**: Data visualization

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Commit your changes (`git commit -am 'Add new feature'`)
4. Push to the branch (`git push origin feature/new-feature`)
5. Create a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- CICIDS-2017 dataset creators
- University of New Brunswick (UNB)
- Canadian Institute for Cybersecurity (CIC)
