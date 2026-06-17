# FactShield AI — Full Stack Setup Guide

## Project Structure
```
factshield/
├── app.py               # Flask backend (main entry point)
├── fact_check.py        # Fake news verification module
├── deepfake_detector.py # Deepfake image detection module
├── index.html           # Frontend (open in browser)
├── requirements.txt     # Python dependencies
└── README.md
```

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the Flask backend
```bash
python app.py
```
Backend runs at: http://localhost:5000

### 3. Open the frontend
Open `index.html` in your browser directly, OR serve it:
```bash
# Option A: Python simple server (from project folder)
python -m http.server 8080
# then open http://localhost:8080

# Option B: Just open index.html directly in Chrome/Firefox
```

## API Endpoints

| Method | Endpoint         | Description              |
|--------|-----------------|--------------------------|
| GET    | /               | Health check             |
| POST   | /predict        | Phishing email detection |
| POST   | /verify_news    | Fake news verification   |
| POST   | /detect_deepfake| Deepfake image detection |

### POST /predict
```json
// Request
{ "email": "Your email text here..." }

// Response
{
  "prediction": "Phishing",
  "risk_score": 87.3,
  "confidence": 91.2,
  "is_phishing": true
}
```

### POST /verify_news
```json
// Request
{ "statement": "The Great Wall of China is visible from space." }

// Response
{
  "verdict": "Possibly Fake / Misleading",
  "credibility_score": 42.5,
  "status": "danger",
  "sources_checked": [...]
}
```

### POST /detect_deepfake
```
// Request: multipart/form-data with key "image"

// Response
{
  "prediction": "Deepfake Detected",
  "is_deepfake": true,
  "confidence": 84.5,
  "deepfake_score": 78.2,
  "status": "danger",
  "features": {
    "noise_level": 72.1,
    "edge_anomaly": 65.3,
    "freq_artifact": 80.4,
    "color_variance": 45.2
  }
}
```

## Notes
- Models are auto-built on first run (model.pkl, deepfake_model.h5)
- TensorFlow is optional — heuristic fallback is used if not installed
- Pillow is optional — byte-level analysis used as fallback
- Fake news checking uses Wikipedia API (no API key needed)
