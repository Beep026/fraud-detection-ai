# predict.py
import joblib, os
from PIL import Image
import pytesseract
import numpy as np

# If tesseract not in PATH on Windows:
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# load models
email_clf = joblib.load("models/email_model.pkl")
vectorizer = joblib.load("models/email_vectorizer.pkl")
tx_clf = joblib.load("models/transaction_model.pkl")
scaler = joblib.load("models/transaction_scaler.pkl")

def predict_text_email(text):
    vec = vectorizer.transform([text])
    prob = email_clf.predict_proba(vec)[0]
    pred = email_clf.predict(vec)[0]
    return {"label": int(pred), "confidence": float(np.max(prob))}

def extract_text_from_image(image_path):
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img)
    return text.strip()

def predict_from_image(image_path):
    text = extract_text_from_image(image_path)
    if not text:
        return {"error":"no text extracted"}
    return {"extracted_text": text, **predict_text_email(text)}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", help="Text to classify")
    parser.add_argument("--image", help="Path to image to OCR then classify")
    args = parser.parse_args()

    if args.image:
        out = predict_from_image(args.image)
        print(out)
    elif args.text:
        out = predict_text_email(args.text)
        print(out)
    else:
        print("Provide --text '...' or --image path")
