import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# -----------------------------
# Load dataset
# -----------------------------
print("🔹 Loading dataset...")
df = pd.read_csv("data/creditcard.csv")

# Clean and select useful features
if 'Class' in df.columns:
    df.rename(columns={'Class': 'label'}, inplace=True)

X = df.drop(columns=['label'])
y = df['label']

# -----------------------------
# Add anomaly score (Isolation Forest)
# -----------------------------
print("🔹 Generating anomaly scores (Isolation Forest)...")
iso = IsolationForest(
    n_estimators=150,
    contamination=0.02,  # % of expected anomalies
    random_state=42,
    n_jobs=-1
)

anomaly_scores = iso.fit_predict(X)
df["anomaly_score"] = iso.decision_function(X)
df["is_anomaly"] = (anomaly_scores == -1).astype(int)

# Merge anomaly scores into the main features
X["anomaly_score"] = df["anomaly_score"]
X["is_anomaly"] = df["is_anomaly"]

# -----------------------------
# Train / Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Train Random Forest on hybrid features
# -----------------------------
print("🌲 Training RandomForest on hybrid dataset...")
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=12,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)
preds = rf.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print("\n✅ Hybrid Model Accuracy:", round(accuracy_score(y_test, preds), 3))
print("\nClassification Report:\n", classification_report(y_test, preds))

# -----------------------------
# Save models
# -----------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/hybrid_randomforest.pkl")
joblib.dump(iso, "models/isolation_forest.pkl")

print("\n💾 Models saved successfully in 'models/' folder!")
print("Hybrid fraud detector ready 🚀")
