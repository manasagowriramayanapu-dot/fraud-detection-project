"""
Project: Fraud Detection in Credit Card Transactions
Author: Manasa Gowri Ramayanapu
Internship: ElevateLabs AI/ML Internship — Project Phase

This script performs:
1. Load & preprocess the (highly imbalanced) credit card transactions dataset
2. Apply unsupervised anomaly detection: Isolation Forest & Local Outlier Factor
3. Train a supervised XGBoost classifier
4. Evaluate with confusion matrix, classification report, ROC curve / AUC
5. Save all plots and result CSVs
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import urllib.request

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
    precision_score, recall_score, f1_score, accuracy_score
)
from xgboost import XGBClassifier

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110
OUT_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)

DATA_URL = "https://raw.githubusercontent.com/nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv"
DATA_FILE = "creditcard.csv"

# ---------------------------------------------------------
# 0. Download dataset if not present locally
# ---------------------------------------------------------
if not os.path.exists(DATA_FILE):
    print(f"'{DATA_FILE}' not found locally — downloading (~98 MB, may take a minute)...")
    urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    print("Download complete.\n")

# ---------------------------------------------------------
# 1. Load and preprocess the dataset
# ---------------------------------------------------------
df = pd.read_csv(DATA_FILE)
print("Dataset shape:", df.shape)
print(df["Class"].value_counts(), "\n")

fraud_pct = df["Class"].mean() * 100
print(f"Fraud rate: {fraud_pct:.3f}% of all transactions\n")
print("Missing values:", df.isnull().sum().sum(), "\n")

# Scale 'Amount' and 'Time' (V1-V28 are already PCA-transformed/scaled)
scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])
df["Time_scaled"] = scaler.fit_transform(df[["Time"]])
df = df.drop(columns=["Amount", "Time"])

feature_cols = [c for c in df.columns if c != "Class"]
X = df[feature_cols]
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
print(f"Train fraud cases: {y_train.sum()}, Test fraud cases: {y_test.sum()}\n")

# ===========================================================
# PART A: UNSUPERVISED ANOMALY DETECTION
# ===========================================================
print("=" * 60)
print("PART A: UNSUPERVISED ANOMALY DETECTION")
print("=" * 60)

# --- Isolation Forest ---
iso_forest = IsolationForest(
    n_estimators=200, contamination=fraud_pct / 100, random_state=42, n_jobs=-1
)
iso_forest.fit(X_train)
iso_pred = iso_forest.predict(X_test)
iso_pred = np.where(iso_pred == -1, 1, 0)  # -1 (anomaly) -> 1 (fraud), 1 (normal) -> 0

print("\n--- Isolation Forest ---")
print(f"Precision: {precision_score(y_test, iso_pred):.4f}")
print(f"Recall   : {recall_score(y_test, iso_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, iso_pred):.4f}")

cm_iso = confusion_matrix(y_test, iso_pred)
print("Confusion Matrix:\n", cm_iso)

# --- Local Outlier Factor (novelty=True so it can predict on unseen test data) ---
lof = LocalOutlierFactor(n_neighbors=20, contamination=fraud_pct / 100, novelty=True, n_jobs=-1)
lof.fit(X_train)
lof_pred = lof.predict(X_test)
lof_pred = np.where(lof_pred == -1, 1, 0)

print("\n--- Local Outlier Factor ---")
print(f"Precision: {precision_score(y_test, lof_pred):.4f}")
print(f"Recall   : {recall_score(y_test, lof_pred):.4f}")
print(f"F1 Score : {f1_score(y_test, lof_pred):.4f}")

cm_lof = confusion_matrix(y_test, lof_pred)
print("Confusion Matrix:\n", cm_lof)

# Plot both anomaly-detection confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.heatmap(cm_iso, annot=True, fmt="d", cmap="Oranges", ax=axes[0],
            xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
axes[0].set_title("Isolation Forest")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

sns.heatmap(cm_lof, annot=True, fmt="d", cmap="Purples", ax=axes[1],
            xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
axes[1].set_title("Local Outlier Factor")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/anomaly_detection_confusion_matrices.png")
plt.close()

# ===========================================================
# PART B: SUPERVISED CLASSIFICATION (XGBoost)
# ===========================================================
print("\n" + "=" * 60)
print("PART B: SUPERVISED CLASSIFICATION (XGBoost)")
print("=" * 60)

# Handle imbalance using scale_pos_weight (ratio of negative to positive class)
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print(f"scale_pos_weight (class imbalance ratio): {scale_pos_weight:.1f}\n")

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.1,
    scale_pos_weight=scale_pos_weight,
    eval_metric="aucpr",
    random_state=42,
    n_jobs=-1,
)
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
y_proba = xgb_model.predict_proba(X_test)[:, 1]

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_proba)

print(f"Accuracy : {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"Recall   : {rec:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC-AUC  : {roc_auc:.4f}\n")
print("Classification Report:\n", classification_report(y_test, y_pred, target_names=["Normal", "Fraud"]))

cm_xgb = confusion_matrix(y_test, y_pred)
print("Confusion Matrix:\n", cm_xgb)

plt.figure(figsize=(6, 5))
sns.heatmap(cm_xgb, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Normal", "Fraud"], yticklabels=["Normal", "Fraud"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("XGBoost Confusion Matrix")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/xgboost_confusion_matrix.png")
plt.close()

# ---------------------------------------------------------
# ROC Curve
# ---------------------------------------------------------
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.figure(figsize=(7, 6))
plt.plot(fpr, tpr, color="darkorange", linewidth=2, label=f"XGBoost ROC (AUC = {roc_auc:.4f})")
plt.plot([0, 1], [0, 1], color="navy", linestyle="--", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — XGBoost Fraud Classifier")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/roc_curve.png")
plt.close()

# ---------------------------------------------------------
# Feature importances (top 15)
# ---------------------------------------------------------
importances = pd.DataFrame({
    "Feature": X.columns,
    "Importance": xgb_model.feature_importances_
}).sort_values("Importance", ascending=False).head(15)
importances.to_csv("feature_importances.csv", index=False)

plt.figure(figsize=(9, 7))
sns.barplot(x="Importance", y="Feature", data=importances, color="seagreen")
plt.title("Top 15 Feature Importances — XGBoost")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/feature_importances.png")
plt.close()

# ---------------------------------------------------------
# Model comparison summary
# ---------------------------------------------------------
comparison = pd.DataFrame({
    "Model": ["Isolation Forest", "Local Outlier Factor", "XGBoost"],
    "Precision": [
        precision_score(y_test, iso_pred),
        precision_score(y_test, lof_pred),
        prec,
    ],
    "Recall": [
        recall_score(y_test, iso_pred),
        recall_score(y_test, lof_pred),
        rec,
    ],
    "F1 Score": [
        f1_score(y_test, iso_pred),
        f1_score(y_test, lof_pred),
        f1,
    ],
})
comparison.to_csv("model_comparison.csv", index=False)
print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)
print(comparison.to_string(index=False))

x_pos = np.arange(len(comparison))
width = 0.25
plt.figure(figsize=(9, 6))
plt.bar(x_pos - width, comparison["Precision"], width, label="Precision")
plt.bar(x_pos, comparison["Recall"], width, label="Recall")
plt.bar(x_pos + width, comparison["F1 Score"], width, label="F1 Score")
plt.xticks(x_pos, comparison["Model"])
plt.ylabel("Score")
plt.title("Model Comparison: Anomaly Detection vs Supervised Classification")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/model_comparison.png")
plt.close()

print("\nAll plots saved in 'plots/' folder.")
print("Result CSVs saved: feature_importances.csv, model_comparison.csv")
