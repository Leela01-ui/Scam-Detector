from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
from transformers import pipeline
import re
import logging

app = Flask(__name__)
CORS(app)

# ---- Logging ----
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---- Model setup ----
try:
    classifier = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
    logger.info("Transformer model loaded successfully.")
except Exception as e:
    logger.warning(f"Could not load transformer model: {e}")
    classifier = None

# ---- Heuristics ----
PHISHING_KEYWORDS = [
    "verify your account", "verify now", "login urgently", "update your password", "click here",
    "limited time", "account suspended", "bank account", "credit card", "security alert",
    "unusual activity", "permanently disabled", "confirm your identity", "provide your",
    "action required", "reset your password", "you won", "congratulations, you won"
]

URL_REGEX = re.compile(r"http[s]?://[^\s]+", re.IGNORECASE)
URGENT_REGEX = re.compile(r"\b(urgent|immediately|now|24 hours|as soon as possible|action required|verify|suspend)\b", re.IGNORECASE)

def phishing_score(text: str) -> float:
    t = text.lower()
    kw_matches = sum(1 for kw in PHISHING_KEYWORDS if kw in t)
    urls = URL_REGEX.findall(text)
    url_penalty = min(len(urls) * 1.2, 3.0)
    urgent_matches = len(URGENT_REGEX.findall(text))
    urgent_penalty = min(urgent_matches * 1.0, 3.0)
    sensitive_patterns = ["credit card", "card number", "cvv", "password", "ssn", "social security"]
    sensitive_matches = sum(1 for pat in sensitive_patterns if pat in t)
    sensitive_penalty = min(sensitive_matches * 2.0, 4.0)
    suspicious_from = 0
    m_from = re.search(r"from:\s*([^\s,<>]+)", t)
    if m_from:
        domain = m_from.group(1)
        if "-" in domain or "secure" in domain or "payments" in domain:
            suspicious_from = 0.8
    raw_score = kw_matches + url_penalty + urgent_penalty + sensitive_penalty + suspicious_from
    normalized = raw_score / 10.0
    normalized = max(0.0, min(1.0, normalized))
    return normalized

def model_sentiment_score(text: str) -> float:
    if classifier is None:
        return 0.5
    try:
        out = classifier(text[:512])
        if isinstance(out, list) and len(out) > 0:
            result = out[0]
            label = result.get("label", "").upper()
            score = float(result.get("score", 0.5))
            if label == "POSITIVE":
                return min(1.0, 0.6 + 0.4 * score)
            else:
                return max(0.0, 0.4 - 0.4 * score)
    except Exception as e:
        logger.warning(f"Model inference failed: {e}")
        return 0.5
    return 0.5

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json(force=True)
        text = str(data.get("text", "") or "")
    except Exception:
        return jsonify({"error": "Invalid request"}), 400

    # ---- Step 1: Risk scores ----
    phishing_risk = phishing_score(text)
    model_safety = model_sentiment_score(text)
    final_risk = 0.6 * phishing_risk + 0.4 * (1.0 - model_safety)
    final_risk = max(0.0, min(1.0, final_risk))
    trust_score = round(1.0 - final_risk, 4)

    # ---- Step 2: Labels ----
    if final_risk > 0.7:
        label = "Potential Scam / Fake News ❌"
    elif final_risk > 0.4:
        label = "Slightly Suspicious ⚠️"
    else:
        label = "Likely Safe / Genuine ✅"

    # ---- Step 3: Detailed risk analysis ----
    urls = URL_REGEX.findall(text)
    keywords_found = [kw for kw in PHISHING_KEYWORDS if kw in text.lower()]
    urgent_found = URGENT_REGEX.findall(text)
    sensitive_found = [pat for pat in ["credit card", "card number", "cvv", "password", "ssn"] if pat in text.lower()]
    risk_details = {
        "keywords_detected": keywords_found,
        "urls_detected": urls,
        "urgent_words": urgent_found,
        "sensitive_info_requests": sensitive_found
    }

    # ---- Step 4: Recommended actions ----
    if final_risk > 0.7:
        recommended_action = [
            "Do not click any links or attachments.",
            "Change your password immediately.",
            "Enable Two-Factor Authentication (2FA).",
            "Report email as phishing to your provider."
        ]
    elif final_risk > 0.4:
        recommended_action = [
            "Check links carefully before clicking.",
            "Do not provide sensitive info without verification."
        ]
    else:
        recommended_action = ["Email appears safe, no action needed."]

    # ---- Step 5: Logging ----
    logger.info(f"pred -> phishing_risk={phishing_risk:.3f}, model_safety={model_safety:.3f}, final_risk={final_risk:.3f}, trust={trust_score}")

    # ---- Step 6: JSON response ----
    return jsonify({
        "predictions": [{
            "text": text,
            "label": label,
            "trust_score": trust_score,
            "risk_details": risk_details,
            "recommended_action": recommended_action,
            "phishing_risk": round(phishing_risk, 4),
            "model_safety": round(model_safety, 4),
            "final_risk": round(final_risk, 4)
        }]
    })

@app.route('/debug', methods=['GET'])
def debug():
    t = request.args.get("type", "low")
    if t == "high_risk":
        sample = "From: support@secure-payments-example.com\nSubject: URGENT - Verify your account now\nClick here: http://phishy.example/verify\nProvide your credit card number and cvv."
    elif t == "medium":
        sample = "Hello,\nWe noticed some unusual activity. Please login to your account and check recent transactions.\nThanks."
    else:
        sample = "From: notify@bankofficial.com\nSubject: Monthly statement available\nHello John, your statement is ready. No action required."

    phishing_risk = phishing_score(sample)
    model_safety = model_sentiment_score(sample)
    final_risk = 0.6 * phishing_risk + 0.4 * (1.0 - model_safety)
    final_risk = max(0.0, min(1.0, final_risk))
    trust_score = round(1.0 - final_risk, 4)
    label = "Potential Scam / Fake News ❌" if final_risk > 0.5 else "Likely Safe / Genuine ✅"

    return jsonify({
        "sample_text": sample,
        "predictions": [{
            "text": sample,
            "label": label,
            "trust_score": trust_score,
            "phishing_risk": round(phishing_risk, 4),
            "model_safety": round(model_safety, 4),
            "final_risk": round(final_risk, 4)
        }]
    })

if __name__ == "__main__":
    app.run(debug=True)
 