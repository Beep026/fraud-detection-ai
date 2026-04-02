import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import joblib
import random

# -----------------------------
# 🧠 Step 1: Generate Synthetic Dataset
# -----------------------------

np.random.seed(42)

n_samples = 10000
fraud_ratio = 0.05  # 5% fraud

user_id = np.random.randint(1000, 5000, n_samples)
avg_transaction_amount = np.random.uniform(100, 5000, n_samples)
transaction_amount = avg_transaction_amount * np.random.uniform(0.5, 2.5, n_samples)
transaction_time_hour = np.random.randint(0, 24, n_samples)
geo_distance_from_home = np.random.uniform(0, 100, n_samples)
transaction_frequency = np.random.randint(1, 50, n_samples)
device_type = np.random.choice(['mobile', 'desktop', 'tablet'], n_samples)
merchant_category = np.random.choice(['groceries', 'electronics', 'travel', 'fashion', 'gaming', 'others'], n_samples)
is_new_recipient = np.random.choice([0, 1], n_samples)
account_age_days = np.random.randint(1, 1000, n_samples)

# Fraud pattern logic
fraud_label = []
for i in range(n_samples):
    if (transaction_amount[i] > avg_transaction_amount[i] * 2.0) and \
       (geo_distance_from_home[i] > 50) and \
       (transaction_time_hour[i] >= 22 or transaction_time_hour[i] <= 5):
        fraud_label.append(1)
    else:
        fraud_label.append(0)

# Add some random frauds
for i in random.sample(range(n_samples), int(fraud_ratio * n_samples)):
    fraud_label[i] = 1

data = pd.DataFrame({
    'user_id': user_id,
    'transaction_amount': transaction_amount,
    'avg_transaction_amount': avg_transaction_amount,
    'transaction_time_hour': transaction_time_hour,
    'geo_distance_from_home': geo_distance_from_home,
    'transaction_frequency': transaction_frequency,
    'device_type': device_type,
    'merchant_category': merchant_category,
    'is_new_recipient': is_new_recipient,
    'account_age_days': account_age_days,
    'fraud_label': fraud_label
})

# -----------------------------
# 🧹 Step 2: Preprocessing
# -----------------------------
label_encoders = {}
for col in ['device_type', 'merchant_category']:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

X = data.drop(columns=['fraud_label'])
y = data['fraud_label']

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# 🤖 Step 3: Train Models
# -----------------------------
# Isolation Forest (Unsupervised)
iso_forest = IsolationForest(contamination=fraud_ratio, random_state=42)
iso_forest.fit(X_scaled)
iforest_scores = -iso_forest.decision_function(X_scaled)

# Random Forest (Supervised)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)
print("🎯 RandomForest Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -----------------------------
# 🧩 Step 4: Save Models
# -----------------------------
joblib.dump(iso_forest, "models/transaction_iforest.pkl")
joblib.dump(rf_model, "models/transaction_rf.pkl")
joblib.dump(scaler, "models/transaction_scaler.pkl")
joblib.dump(label_encoders, "models/transaction_label_encoders.pkl")

print("✅ Models saved successfully in 'models/' folder!")
