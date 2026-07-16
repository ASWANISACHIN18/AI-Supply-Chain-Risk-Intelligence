import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

# =========================
# STEP 1 — Load Data
# =========================

df = pd.read_csv("BostonHousing.csv")
df = df.dropna()

X = df.copy()

# =========================
# STEP 2 — Scaling
# =========================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# STEP 3 — Models
# =========================

iso = IsolationForest(contamination=0.05, random_state=42)
lof = LocalOutlierFactor(n_neighbors=20, contamination=0.05)
svm = OneClassSVM(nu=0.05)

iso_pred = iso.fit_predict(X_scaled)
lof_pred = lof.fit_predict(X_scaled)
svm.fit(X_scaled)
svm_pred = svm.predict(X_scaled)

# Convert
iso_pred = np.where(iso_pred == -1, 1, 0)
lof_pred = np.where(lof_pred == -1, 1, 0)
svm_pred = np.where(svm_pred == -1, 1, 0)

# =========================
# STEP 4 — Ensemble
# =========================

df["iso"] = iso_pred
df["lof"] = lof_pred
df["svm"] = svm_pred

df["anomaly_votes"] = df["iso"] + df["lof"] + df["svm"]

df["final_anomaly"] = df["anomaly_votes"].apply(lambda x: 1 if x >= 2 else 0)

# =========================
# STEP 5 — Anomaly Score
# =========================

iso_score = -iso.decision_function(X_scaled)

df["anomaly_score"] = iso_score

# Normalize score
df["risk_score"] = (df["anomaly_score"] - df["anomaly_score"].min()) / (
    df["anomaly_score"].max() - df["anomaly_score"].min()
)

# =========================
# STEP 6 — Top Contributing Feature
# =========================

feature_deviation = np.abs(X_scaled - X_scaled.mean(axis=0))

df["top_feature"] = X.columns[np.argmax(feature_deviation, axis=1)]

# =========================
# STEP 7 — Risk Category
# =========================

def risk_level(score):
    if score > 0.7:
        return "High"
    elif score > 0.4:
        return "Medium"
    else:
        return "Low"

df["risk_level"] = df["risk_score"].apply(risk_level)

# =========================
# STEP 8 — Save
# =========================

df.to_csv("elite_anomaly_output.csv", index=False)

print("Elite Anomaly Detection Completed ✅")
print(df["risk_level"].value_counts())
