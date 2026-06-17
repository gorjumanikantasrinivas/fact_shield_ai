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
5000
📸 Screenshots
Home Page

<img width="1911" height="847" alt="Screenshot 2026-06-17 231520" src="https://github.com/user-attachments/assets/ae2d3190-74c8-4d0d-aa5f-acc36c5fd23a" />


Deepfake Detection Module

<img width="1912" height="850" alt="Screenshot 2026-06-17 231550" src="https://github.com/user-attachments/assets/ea36dc00-a371-4317-a603-13792f0f72c9" />


Fake News Detection Module

<img width="1902" height="828" alt="Screenshot 2026-06-17 232117" src="https://github.com/user-attachments/assets/b5738629-2f4e-4a4d-b50c-0b2e563585de" />


Phishing Detection Module

<img width="1896" height="843" alt="Screenshot 2026-06-17 232343" src="https://github.com/user-attachments/assets/f85b6476-298d-4e04-9c84-1d0f656351e2" />


Scam Reporting Portal

<img width="1902" height="847" alt="Screenshot 2026-06-17 232407" src="https://github.com/user-attachments/assets/ec12b31e-9e09-4ff8-9c51-e13b8835057c" />



🔄 System Workflow
User submits text, email, image, or video.
Flask backend receives the request.
Appropriate AI model processes the input.
Prediction is generated.
Results are displayed instantly.
Users can optionally submit scam reports.
🎯 Applications
Cybersecurity Awareness
Scam Prevention
Fake News Verification
Deepfake Detection
Educational Research
Social Media Safety
📈 Future Enhancements
Real-time URL Reputation Analysis
Browser Extension Integration
Multi-language Support
Advanced Video Deepfake Detection
Cloud Deployment
User Authentication System
Analytics Dashboard
🏆 Key Benefits
Protects users from phishing attacks.
Helps identify misinformation.
Detects manipulated media content.
Encourages community scam reporting.
Provides a unified security platform.

## Notes
- Models are auto-built on first run (model.pkl, deepfake_model.h5)
- TensorFlow is optional — heuristic fallback is used if not installed
- Pillow is optional — byte-level analysis used as fallback
- Fake news checking uses Wikipedia API (no API key needed)
