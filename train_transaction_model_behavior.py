import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib, os

print("🧠 Loading transaction dataset...")
df = pd.read_csv("data/creditcard.csv")

if 'Class' in df.columns:
    df.rename(columns={'Class': 'label'}, inplace=True)

# -----------------------------
# Step 1: Basic preprocessing
# -----------------------------
df['Time'] = pd.to_datetime(df['Time'], unit='s', errors='coerce')
df.sort_values(by='Time', inplace=True)

# -----------------------------
# Step 2: Create behavioral features
# -----------------------------
print("🧩 Creating behavioral features...")

df['tx_diff'] = df['Amount'].diff().fillna(0)
df['tx_gap'] = df['Time'].diff().dt.total_seconds().fillna(0)
df['rolling_avg'] = df['Amount'].rolling(window=5, min_periods=1).mean()
df['rolling_std'] = df['Amount'].rolling(window=5, min_periods=1).std().fillna(0)
df['z_score'] = (df['Amount'] - df['rolling_avg']) / (df['rolling_std'] + 1e-6)

# Replace infinities from z-scores
df.replace([np.inf, -np.inf], 0, inplace=True)

# -----------------------------
# Step 3: Anomaly detection (Isolation Forest)
# -----------------------------
print("🌲 Running Isolation Forest for anomaly scores...")
features = ['Amount', 'tx_diff', 'tx_gap', 'rolling_avg', 'rolling_std', 'z_score']

iso = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42,
    n_jobs=-1
)
df['anomaly_score'] = iso.fit_predict(df[features])
df['anomaly_value'] = iso.decision_function(df[features])

# -----------------------------
# Step 4: Combine for RandomForest
# -----------------------------
train_features = features + ['anomaly_value']
X = df[train_features]
y = df['label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

print("🚀 Training behavior-aware fraud model...")
rf.fit(X_train, y_train)
preds = rf.predict(X_test)

print("\n✅ Accuracy:", round(accuracy_score(y_test, preds), 3))
print("\nClassification Report:\n", classification_report(y_test, preds))

# -----------------------------
# Step 5: Save models
# -----------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/behavioral_fraud_rf.pkl")
joblib.dump(iso, "models/behavioral_isoforest.pkl")
joblib.dump(scaler, "models/behavioral_scaler.pkl")

print("\n💾 Saved behavior-aware models successfully!")
print("System ready for full fraud + behavior integration 🚀")
