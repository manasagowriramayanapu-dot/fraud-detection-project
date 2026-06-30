# Fraud Detection in Credit Card Transactions

**Project Phase (2 Weeks):** ElevateLabs AI/ML Internship
**Name:** Manasa Gowri Ramayanapu
**Roll No:** 24261A05R5

## 📌 Objective
Identify fraudulent credit card transactions using anomaly detection (Isolation Forest, Local Outlier Factor) and a supervised XGBoost classifier, on a real-world, highly imbalanced dataset.

## 🛠 Tools Used
- Python 3
- Pandas, NumPy
- Scikit-learn (`IsolationForest`, `LocalOutlierFactor`, `StandardScaler`, `train_test_split`, metrics)
- XGBoost (`XGBClassifier`)
- Matplotlib & Seaborn
- ReportLab (for the PDF project report)

## 📂 Dataset
**Credit Card Fraud Detection dataset** (ULB Machine Learning Group, via Kaggle) — 284,807 transactions made by European cardholders over two days in September 2013. 28 features (`V1`–`V28`) are anonymized PCA components; `Time` and `Amount` are the only original (non-PCA) features. Target: `Class` (1 = fraud, 0 = normal). Only 492 transactions (0.173%) are fraudulent — an extreme class imbalance.

> **Note on dataset size:** The full dataset is ~98 MB, just under GitHub's hard file-size limits but inconvenient to host directly. `fraud_detection.py` **automatically downloads the full dataset** from a public mirror if `creditcard.csv` isn't found locally — just run the script and it handles this for you. A smaller `creditcard_sample.csv` (5,492 rows: all 492 fraud cases + 5,000 random normal transactions) is included in this repo for quick inspection/preview only; it is **not** used by the script.

## 📁 Files in this Repository
| File | Description |
|---|---|
| `fraud_detection.py` | Main script — full pipeline (auto-downloads dataset, preprocessing, anomaly detection, XGBoost training, evaluation, plots) |
| `generate_report.py` | Script that generates the 2-page PDF project report |
| `Fraud_Detection_Project_Report.pdf` | Final 2-page submission report (Introduction, Abstract, Tools, Steps, Conclusion) |
| `creditcard_sample.csv` | Small preview sample of the dataset (not used by the script) |
| `feature_importances.csv` | Top 15 XGBoost feature importances |
| `model_comparison.csv` | Precision/Recall/F1 comparison across all 3 models |
| `plots/anomaly_detection_confusion_matrices.png` | Isolation Forest & LOF confusion matrices |
| `plots/xgboost_confusion_matrix.png` | XGBoost confusion matrix |
| `plots/roc_curve.png` | XGBoost ROC curve |
| `plots/feature_importances.png` | Top 15 feature importance bar chart |
| `plots/model_comparison.png` | Bar chart comparing all 3 models |

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost reportlab
python fraud_detection.py        # downloads dataset automatically if not present, runs full pipeline
python generate_report.py        # regenerates the PDF report
```

## 📊 What I Did
1. **Loaded and preprocessed** the dataset — standardized `Amount` and `Time` (the only non-PCA-transformed features), confirmed no missing values.
2. **Stratified 80/20 train-test split** to preserve the original fraud ratio in both sets.
3. **Unsupervised anomaly detection:**
   - **Isolation Forest** — isolates anomalies via random recursive partitioning; anomalies require fewer splits to isolate.
   - **Local Outlier Factor (novelty mode)** — flags points whose local density is significantly lower than their neighbors'.
4. **Supervised classification with XGBoost**, using `scale_pos_weight` to make the model weight the rare fraud class proportionally higher, instead of resampling (SMOTE/undersampling) the data.
5. **Evaluated all models** using precision, recall, F1-score, confusion matrices, and ROC-AUC (for XGBoost).
6. **Interpreted feature importances** from XGBoost to see which anonymized features carry the strongest fraud signal.
7. **Compared all 3 approaches** side by side.

## 📈 Results

| Model | Precision | Recall | F1 Score | ROC-AUC |
|---|---|---|---|---|
| Isolation Forest | 0.250 | 0.276 | 0.262 | — |
| Local Outlier Factor | 0.000 | 0.000 | 0.000 | — |
| **XGBoost** | **0.872** | **0.837** | **0.854** | **0.978** |

**XGBoost confusion matrix** (test set, 56,962 transactions, 98 actual frauds):
```
                  Predicted Normal   Predicted Fraud
Actual Normal           56852               12
Actual Fraud                16               82
```
Overall accuracy: 99.95%. Only 28 total misclassifications out of nearly 57,000 transactions.

## 🔍 Key Findings / Inferences
- **Supervised learning massively outperforms unsupervised anomaly detection** when labeled fraud data is available: XGBoost's F1-score (0.854) is more than 3x Isolation Forest's (0.262), and Local Outlier Factor failed to correctly identify any fraud cases at this contamination setting — it's much better suited to detecting *novel* outlier patterns rather than this specific fraud distribution.
- **Accuracy alone is meaningless on this dataset** — even a model that predicts "normal" for every transaction would score 99.83% accuracy purely due to the extreme class imbalance. Precision, recall, F1, and ROC-AUC are the metrics that actually matter here.
- **`scale_pos_weight` was an effective imbalance-handling strategy** for XGBoost — it avoided the need to artificially oversample (SMOTE) or undersample the data, while still achieving strong recall (83.7%) on the minority fraud class.
- **There's a real precision-recall trade-off in fraud detection**: of the 98 actual fraud cases in the test set, the model caught 82 (recall 83.7%) but also raised 12 false alarms. In a production setting, this threshold could be tuned further depending on whether the business prioritizes catching more fraud (raise recall, accept more false positives for manual review) or minimizing customer friction from false declines (raise precision).
- **Certain anonymized PCA components carry a disproportionately strong fraud signal**, visible in the feature importance chart — while we can't know their real-world meaning (the dataset is anonymized for confidentiality), this confirms that even PCA-transformed/anonymized features retain strong, learnable structure for fraud detection.

## ❓ Notes for Interview Prep
This project directly demonstrates several of the Top 50 interview topics provided: handling imbalanced datasets, evaluation metrics beyond accuracy (precision/recall/F1/ROC-AUC), the bias-variance and overfitting considerations of ensemble models, the difference between bagging (Random Forest, used in Task 5) and boosting (XGBoost, used here), and the practical application of anomaly detection vs supervised classification for the same real-world problem.
