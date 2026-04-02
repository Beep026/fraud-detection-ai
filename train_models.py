# ==========================
# FRAUD DETECTION AI - V2
# Email (Spam) + Transaction Model
# ==========================

import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, accuracy_score
from sklearn.ensemble import RandomForestClassifier
import joblib

# Create models directory if not exists
os.makedirs("models", exist_ok=True)

print("🚀 Starting Fraud Detection AI model training...\n")

# ==========================
# EMAIL/SPAM DETECTION MODEL
# ==========================

try:
    print("=== EMAIL FRAUD DETECTION ===")
    df = pd.read_csv("data/spam.csv", encoding="latin-1")

    # Use only the first two columns
    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]

    # Encode labels: ham = 0, spam = 1
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    y_pred = model.predict(X_test_vec)

    print(f"\nEmail Model Accuracy: {accuracy_score(y_test, y_pred)}")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "models/email_model.pkl")
    joblib.dump(vectorizer, "models/email_vectorizer.pkl")

    print("✅ Email model and vectorizer saved successfully to /models\n")

except Exception as e:
    print(f"❌ Email model training failed: {e}\n")

# ==========================
# TRANSACTION FRAUD DETECTION MODEL
# ==========================

try:
    print("=== TRANSACTION FRAUD DETECTION ===")
    df2 = pd.read_csv("data/creditcard.csv")

    X = df2.drop(columns=["Class"])
    y = df2["Class"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model2 = RandomForestClassifier(n_estimators=100, random_state=42)
    model2.fit(X_train_scaled, y_train)
    y_pred2 = model2.predict(X_test_scaled)

    print(f"\nTransaction Model Accuracy: {accuracy_score(y_test, y_pred2)}")
    print(classification_report(y_test, y_pred2))

    joblib.dump(model2, "models/transaction_model.pkl")
    joblib.dump(scaler, "models/transaction_scaler.pkl")

    print("✅ Transaction model and scaler saved successfully to /models\n")

except Exception as e:
    print(f"❌ Transaction model training failed: {e}\n")

print("🎯 All models trained and saved successfully!")

