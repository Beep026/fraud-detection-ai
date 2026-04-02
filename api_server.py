from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from PIL import Image
import io
import pytesseract

# -----------------------------
# Initialize FastAPI
# -----------------------------
app = FastAPI()

# Allow frontend (React) access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # or ["http://localhost:3000"] for stricter
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------
# Load Models
# -----------------------------
print("🧠 Loading DistilBERT text model...")
text_model = joblib.load("models/email_model.pkl")
vectorizer = joblib.load("models/email_vectorizer.pkl")

print("💾 Loading hybrid transaction models...")
hybrid_rf = joblib.load("models/hybrid_randomforest.pkl")
iso_forest = joblib.load("models/isolation_forest.pkl")

print("✅ All models loaded successfully!")


# -----------------------------
# API Routes
# -----------------------------
@app.get("/")
def root():
    return {"message": "Fraud Detection AI Backend is running 🚀"}


# -----------------------------
# 1️⃣ Text Fraud Detection
# -----------------------------
@app.post("/predict/text")
async def predict_text(text: str = Form(...)):
    try:
        features = vectorizer.transform([text])
        prediction = text_model.predict(features)[0]
        confidence = np.max(text_model.predict_proba(features))

        label = "Fraudulent / Scam" if prediction == 1 else "Safe / Genuine"

        return {
            "prediction": label,
            "confidence": round(float(confidence), 4)
        }
    except Exception as e:
        return {"error": str(e)}


# -----------------------------
# 2️⃣ Screenshot Fraud Detection
# -----------------------------
@app.post("/predict/screenshot")
async def predict_screenshot(file: UploadFile = File(...)):
    try:
        image = Image.open(io.BytesIO(await file.read()))
        extracted_text = pytesseract.image_to_string(image)

        features = vectorizer.transform([extracted_text])
        prediction = text_model.predict(features)[0]
        confidence = np.max(text_model.predict_proba(features))

        label = "Fraudulent / Scam" if prediction == 1 else "Safe / Genuine"

        return {
            "prediction": label,
            "confidence": round(float(confidence), 4),
            "extracted_text": extracted_text
        }
    except Exception as e:
        return {"error": str(e)}




