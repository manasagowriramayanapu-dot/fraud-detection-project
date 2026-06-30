"""
Generates the 1-2 page project report PDF required for submission.
"""

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, ListFlowable, ListItem
)
from reportlab.lib.enums import TA_JUSTIFY

doc = SimpleDocTemplate(
    "Fraud_Detection_Project_Report.pdf",
    pagesize=A4,
    topMargin=0.6 * inch,
    bottomMargin=0.6 * inch,
    leftMargin=0.7 * inch,
    rightMargin=0.7 * inch,
)

styles = getSampleStyleSheet()
title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], fontSize=16, spaceAfter=4)
subtitle_style = ParagraphStyle("SubtitleStyle", parent=styles["Normal"], fontSize=10, textColor=colors.grey, spaceAfter=10)
heading_style = ParagraphStyle("HeadingStyle", parent=styles["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1a3c6e"))
body_style = ParagraphStyle("BodyStyle", parent=styles["Normal"], fontSize=9.5, leading=13, alignment=TA_JUSTIFY, spaceAfter=4)
bullet_style = ParagraphStyle("BulletStyle", parent=styles["Normal"], fontSize=9.5, leading=13)

story = []

# Title
story.append(Paragraph("Fraud Detection in Credit Card Transactions", title_style))
story.append(Paragraph(
    "Manasa Gowri Ramayanapu | Roll No: 24261A05Q6 | ElevateLabs AI/ML Internship — Project Phase",
    subtitle_style
))

# Introduction
story.append(Paragraph("Introduction", heading_style))
story.append(Paragraph(
    "Credit card fraud causes significant financial losses to banks and customers worldwide every year. "
    "With the rapid growth of digital transactions, manually identifying fraudulent activity is no longer "
    "feasible, making machine learning an essential tool for automated, real-time fraud detection. This project "
    "builds a fraud detection system using a real-world, highly imbalanced credit card transactions dataset, "
    "combining both unsupervised anomaly detection techniques and a supervised gradient boosting classifier to "
    "identify fraudulent transactions accurately.",
    body_style
))

# Abstract
story.append(Paragraph("Abstract", heading_style))
story.append(Paragraph(
    "The dataset used contains 284,807 European cardholder transactions from September 2013, of which only "
    "492 (0.173%) are fraudulent — a classic example of extreme class imbalance. Two unsupervised anomaly "
    "detection methods, Isolation Forest and Local Outlier Factor, were first applied to detect fraud purely "
    "based on statistical outlier behavior, without using fraud labels during training. A supervised XGBoost "
    "classifier was then trained on the labeled data, using a class-weighting strategy (scale_pos_weight) to "
    "counter the imbalance instead of resampling the data. The supervised model substantially outperformed both "
    "unsupervised methods, achieving 99.95% overall accuracy, 87.2% precision, and 83.7% recall on fraud "
    "transactions, with an ROC-AUC of 0.978 — demonstrating that combining domain-appropriate preprocessing with "
    "an ensemble boosting algorithm is highly effective for this type of rare-event classification problem.",
    body_style
))

# Tools Used
story.append(Paragraph("Tools Used", heading_style))
tools_data = [
    ["Category", "Tools / Libraries"],
    ["Language", "Python 3"],
    ["Data Handling", "Pandas, NumPy"],
    ["Visualization", "Matplotlib, Seaborn"],
    ["Anomaly Detection", "Scikit-learn (Isolation Forest, Local Outlier Factor)"],
    ["Classification Model", "XGBoost (XGBClassifier)"],
    ["Preprocessing & Evaluation", "Scikit-learn (StandardScaler, train_test_split, classification metrics)"],
]
tools_table = Table(tools_data, colWidths=[1.7 * inch, 4.3 * inch])
tools_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3c6e")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 9),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))
story.append(tools_table)
story.append(Spacer(1, 6))

# Steps Involved
story.append(Paragraph("Steps Involved in Building the Project", heading_style))
steps = [
    "Loaded the Kaggle Credit Card Fraud dataset (284,807 transactions, 31 columns: 28 PCA-transformed features V1-V28, plus Time, Amount, and Class).",
    "Preprocessed the data: standardized the 'Amount' and 'Time' columns (V1-V28 were already PCA-scaled); confirmed no missing values.",
    "Split the data into 80% train / 20% test using a stratified split to preserve the original fraud ratio in both sets.",
    "Applied Isolation Forest, which isolates anomalies via random feature partitioning, scoring transactions as outliers if they are isolated quickly.",
    "Applied Local Outlier Factor (LOF) in novelty-detection mode, which flags points with significantly lower local density than their neighbors.",
    "Trained an XGBoost classifier on the labeled training data, using scale_pos_weight to make the model pay proportionally more attention to the rare fraud class instead of oversampling/undersampling the data.",
    "Evaluated all three models on the held-out test set using precision, recall, F1-score, confusion matrices, and ROC-AUC (for XGBoost).",
    "Extracted and visualized XGBoost's top 15 feature importances to interpret which transaction characteristics most strongly signal fraud.",
    "Compared all three approaches side-by-side to draw conclusions about anomaly detection vs supervised classification for this problem.",
]
story.append(ListFlowable(
    [ListItem(Paragraph(s, bullet_style), spaceAfter=3) for s in steps],
    bulletType="bullet", start="circle", leftIndent=14
))

# Results table
story.append(Paragraph("Key Results", heading_style))
results_data = [
    ["Model", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    ["Isolation Forest", "0.250", "0.276", "0.262", "—"],
    ["Local Outlier Factor", "0.000", "0.000", "0.000", "—"],
    ["XGBoost", "0.872", "0.837", "0.854", "0.978"],
]
results_table = Table(results_data, colWidths=[1.9 * inch, 1 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch])
results_table.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a3c6e")),
    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
    ("FONTSIZE", (0, 0), (-1, -1), 9),
    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f2f2")]),
    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("TOPPADDING", (0, 0), (-1, -1), 4),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
]))
story.append(results_table)
story.append(Spacer(1, 6))

# Conclusion
story.append(Paragraph("Conclusion", heading_style))
story.append(Paragraph(
    "This project demonstrated that supervised learning with appropriate class-imbalance handling significantly "
    "outperforms purely unsupervised anomaly detection for credit card fraud detection on labeled data — XGBoost "
    "achieved over 3x the F1-score of Isolation Forest and far surpassed Local Outlier Factor, which failed to "
    "detect any fraud cases at this contamination setting. The unsupervised methods remain valuable in real-world "
    "systems where fraud labels are unavailable or fraud patterns evolve faster than labels can be collected, "
    "but where labeled historical data exists, a well-tuned supervised model is the stronger choice. Feature "
    "importance analysis also showed that specific PCA components (anonymized for confidentiality) carry the "
    "strongest fraud signal, reinforcing the value of feature interpretation even on transformed data. Overall, "
    "the project reinforced practical skills in handling extreme class imbalance, evaluating rare-event "
    "classifiers using precision/recall/ROC-AUC rather than accuracy alone, and comparing anomaly-detection versus "
    "classification paradigms for the same real-world problem.",
    body_style
))

doc.build(story)
print("Report generated: Fraud_Detection_Project_Report.pdf")
