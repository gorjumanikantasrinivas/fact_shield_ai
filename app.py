from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import os
import pickle
from fact_check import verify_news_statement
from deepfake_detector import analyze_image

app = Flask(__name__, static_folder=".", static_url_path="")
CORS(app)

MODEL_PATH      = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"

PHISHING_TRAIN = [
    ("Dear customer, your account has been suspended. Click here to verify your identity immediately.", 1),
    ("URGENT: Confirm your PayPal account now or it will be closed within 24 hours.", 1),
    ("Congratulations! You have won a $1000 prize. Claim it by clicking the link below.", 1),
    ("Security Alert: Unusual activity detected. Update your payment details to restore access.", 1),
    ("Your Apple ID has been locked. Verify immediately at http://apple-secure.xyz", 1),
    ("We noticed a login from an unknown device. Verify your account or it will be disabled.", 1),
    ("Your bank account requires immediate verification. Provide your SSN to continue.", 1),
    ("FREE Netflix subscription! Click here to claim your 12-month free trial now.", 1),
    ("Amazon: Your order cannot be shipped. Update your credit card details immediately.", 1),
    ("Microsoft Security: Your Windows license has expired. Click here to renew.", 1),
    ("IRS Notice: You owe $3200 in back taxes. Pay now to avoid arrest warrant.", 1),
    ("Dear user, your password has expired. Reset it now to avoid losing access.", 1),
    ("You have been selected for a $500 gift card. Confirm your details to redeem.", 1),
    ("Your social security number has been suspended. Call us immediately.", 1),
    ("Verify your email to continue using our services. Click the link to confirm.", 1),
    ("Hi team, the quarterly report is attached. Please review by EOD Friday.", 0),
    ("Following up on our meeting yesterday — here are the action items we discussed.", 0),
    ("The project update has been posted to the shared drive. Let me know if you have questions.", 0),
    ("Thank you for attending the webinar. The recording is now available in your account.", 0),
    ("Please find attached the invoice for last month services. Payment is due in 30 days.", 0),
    ("Hi Sarah, can we reschedule Tuesday meeting to Wednesday at 2pm? Let me know.", 0),
    ("The new onboarding documents are ready. Please complete them before your start date.", 0),
    ("Team lunch is confirmed for Thursday at noon. See you all there!", 0),
    ("Here is the summary of today standup. Next sync is scheduled for Monday.", 0),
    ("Your subscription renewal is coming up. No action needed it will auto-renew.", 0),
    ("The annual performance review cycle begins next week. Check your calendar for your slot.", 0),
    ("Thanks for your feedback on the product. We will be in touch shortly.", 0),
    ("Monthly newsletter: check out this month highlights from our engineering team.", 0),
    ("Your flight booking confirmation. Reference code: AB1234. Have a great trip!", 0),
    ("Reminder: Town hall meeting tomorrow at 10am. Dial-in details in the calendar invite.", 0),
]

def build_and_save_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    texts  = [t for t, _ in PHISHING_TRAIN]
    labels = [l for _, l in PHISHING_TRAIN]
    vec   = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
    X     = vec.fit_transform(texts)
    model = LogisticRegression(max_iter=1000, C=1.0)
    model.fit(X, labels)
    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vec, f)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    return vec, model

def load_phishing_model():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        return build_and_save_model()
    with open(VECTORIZER_PATH, "rb") as f:
        vec = pickle.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    return vec, model

vectorizer, phishing_model = load_phishing_model()

@app.route("/", methods=["GET"])
def serve_index():
    return send_from_directory(".", "index.html")

@app.route("/predict", methods=["POST"])
def predict_phishing():
    data = request.get_json(force=True)
    email_text = data.get("email", "").strip()
    if not email_text:
        return jsonify({"error": "No email text provided"}), 400
    try:
        X      = vectorizer.transform([email_text])
        pred   = int(phishing_model.predict(X)[0])
        proba  = phishing_model.predict_proba(X)[0]
        risk   = round(float(proba[1]) * 100, 1)
        keywords = [
            "click here","verify your account","urgent","suspended","won a prize",
            "confirm your","unusual activity","password expired","limited time",
            "free","risk free","act now","your account has been",
        ]
        kw_hits = sum(1 for k in keywords if k in email_text.lower())
        risk = min(99.9, risk + kw_hits * 3)
        label = "Phishing" if (pred == 1 or risk >= 50) else "Legitimate"
        return jsonify({
            "prediction":  label,
            "risk_score":  risk,
            "confidence":  round(max(proba) * 100, 1),
            "is_phishing": label == "Phishing",
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/verify_news", methods=["POST"])
def verify_news():
    data      = request.get_json(force=True)
    statement = data.get("statement", "").strip()
    if not statement:
        return jsonify({"error": "No statement provided"}), 400
    try:
        result = verify_news_statement(statement)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/detect_deepfake", methods=["POST"])
def detect_deepfake():
    if "image" not in request.files:
        return jsonify({"error": "No image file uploaded"}), 400
    image_file = request.files["image"]
    if image_file.filename == "":
        return jsonify({"error": "Empty filename"}), 400
    allowed = {"png","jpg","jpeg","gif","bmp","webp"}
    ext = image_file.filename.rsplit(".", 1)[-1].lower()
    if ext not in allowed:
        return jsonify({"error": f"File type .{ext} not supported"}), 400
    try:
        image_bytes = image_file.read()
        result      = analyze_image(image_bytes)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
