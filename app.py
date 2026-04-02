# app.py (v3) - DistilBERT-powered spam detection + EasyOCR + transaction model

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os
import re
import easyocr
from PIL import Image

# Transformers imports
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F

# -----------------------------
# Flask app init
# -----------------------------
app = Flask(__name__)
CORS(app)

# -----------------------------
# Load classical models (transaction)
# -----------------------------
transaction_model = joblib.load("models/transaction_model.pkl")
transaction_scaler = joblib.load("models/transaction_scaler.pkl")

# -----------------------------
# EasyOCR reader (for images)
# -----------------------------
reader = easyocr.Reader(["en"], gpu=False)  # set gpu=True if your env supports CUDA

# -----------------------------
# DistilBERT spam model (Hugging Face)
# -----------------------------
# I'll use a compact spam-finetuned model; change MODEL_NAME to another if you prefer.
MODEL_NAME = "mrm8488/bert-tiny-finetuned-sms-spam-detection"  # small and spam-focused
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert_model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, trust_remote_code=False)

# Put model to available device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bert_model.to(device)
bert_model.eval()

# label mapping: many HF models use label ids. We will infer labels using model config if available;
# fallback mapping below (common for many spam models): 0 -> ham, 1 -> spam
LABELS = {0: "ham", 1: "spam"}

# -----------------------------
# Helpers: text cleaning + OCR
# -----------------------------
def clean_text(text: str) -> str:
    """Basic cleaning: lowercase, remove urls/emails/special chars, normalize whitespace."""
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_text_from_image(image_path: str) -> str:
    """Use EasyOCR to extract text and then clean it."""
    try:
        result = reader.readtext(image_path)
        extracted = " ".join([res[1] for res in result])
        return clean_text(extracted)
    except Exception:
        return ""

# -----------------------------
# BERT prediction wrapper
# -----------------------------
def predict_with_bert(text: str):
    """
    Tokenize, run through DistilBERT, return label and confidence (0-100).
    """
    if not text or text.strip() == "":
        return {"prediction": "ham", "confidence": 0.0, "raw_text": text}

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=256
    )
    # move inputs to device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = bert_model(**inputs)
        logits = outputs.logits  # shape (1, n_labels)
        probs = F.softmax(logits, dim=-1).cpu().numpy()[0]  # numpy array
        pred_id = int(np.argmax(probs))
        confidence = float(probs[pred_id]) * 100.0

    # Try to get label names from model config if available
    try:
        config = bert_model.config
        if hasattr(config, "id2label"):
            label = config.id2label[pred_id]
        else:
            label = LABELS.get(pred_id, str(pred_id))
    except Exception:
        label = LABELS.get(pred_id, str(pred_id))

    # normalize label strings (common names: 'spam'/'ham' or 'LABEL_0' etc.)
    label_str = str(label).lower()
    if "spam" in label_str:
        final_label = "Spam"
    elif "ham" in label_str or "not" in label_str or "legit" in label_str or "ham" in label_str:
        final_label = "Legit"
    else:
        # fallback by id
        final_label = "Spam" if pred_id == 1 else "Legit"

    return {"prediction": final_label, "confidence": round(confidence, 2), "raw_text": text}

# -----------------------------
# Routes
# -----------------------------
@app.route("/")
def home():
    return (
        "<h1>Fraud Detection AI v3 (DistilBERT)</h1>"
        "<p>Use /predict_email (POST JSON), /predict_transaction (POST JSON), /predict_image (POST form-data)</p>"
    )

# Email text endpoint (uses DistilBERT)
@app.route("/predict_email", methods=["POST"])
def predict_email():
    try:
        data = request.get_json(force=True)
        text = data.get("text", "")
        clean = clean_text(text)
        result = predict_with_bert(clean)
        # return also cleaned_text and raw_text to inspect
        return jsonify({
            "input_text": text,
            "cleaned_text": clean,
            "prediction": result["prediction"],
            "confidence": result["confidence"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Transaction endpoint (unchanged)
@app.route("/predict_transaction", methods=["POST"])
def predict_transaction():
    try:
        data = request.get_json(force=True)
        # Expect full feature set (like V1..V28, Time, Amount) — keep same behavior
        features = np.array([list(data.values())]).reshape(1, -1)
        scaled = transaction_scaler.transform(features)
        pred = transaction_model.predict(scaled)[0]
        probs = transaction_model.predict_proba(scaled)[0]
        confidence = float(np.max(probs)) * 100.0
        label = "Fraudulent" if int(pred) == 1 else "Legit"
        return jsonify({
            "input_features": list(data.values()),
            "prediction": label,
            "confidence": round(confidence, 2)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Image OCR -> BERT endpoint
@app.route("/predict_image", methods=["POST"])
def predict_image():
    try:
        if "image" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        image_file = request.files["image"]
        os.makedirs("uploads", exist_ok=True)
        img_path = os.path.join("uploads", image_file.filename)
        image_file.save(img_path)

        # OCR + cleaning
        extracted = extract_text_from_image(img_path)

        # clean up file
        try:
            os.remove(img_path)
        except Exception:
            pass

        if not extracted:
            return jsonify({"error": "No readable text found"}), 400

        # Predict using BERT
        result = predict_with_bert(extracted)
        return jsonify({
            "extracted_text": extracted,
            "prediction": result["prediction"],
            "confidence": result["confidence"]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# -----------------------------
# Run app
# -----------------------------
if __name__ == "__main__":
    # For production, consider running with gunicorn/uvicorn and disable debug
    app.run(host="0.0.0.0", port=5000, debug=True)


