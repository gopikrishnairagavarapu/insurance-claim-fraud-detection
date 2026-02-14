# Insurance Claim Fraud Detection using Machine Learning

## Problem Statement

Insurance fraud detection is a critical task in the insurance industry. Fraudulent claims lead to significant financial losses. The objective of this project is to build and compare multiple machine learning classification models to detect whether an insurance claim is fraudulent or not.

---

## Dataset Description

- Dataset Name: Insurance Claims Fraud Detection
- Number of Instances: 1000
- Number of Features: 39 original features (expanded to 148 after encoding)
- Target Variable: fraud_reported (0 = Not Fraud, 1 = Fraud)
- Class Distribution:
  - Non-Fraud: 753
  - Fraud: 247

The dataset contains customer demographics, policy details, incident details, and claim-related features.

---

## Models Implemented

The following classification models were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. k-Nearest Neighbors
4. Naive Bayes (Gaussian)
5. Random Forest (Ensemble)
6. XGBoost (Ensemble)

---

## Model Comparison Table

| Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|--------|----------|------|-----------|--------|----------|------|
| Logistic Regression | 0.775 | 0.783 | 0.536 | 0.612 | 0.571 | 0.422 |
| Decision Tree | 0.765 | 0.672 | 0.522 | 0.490 | 0.505 | 0.352 |
| kNN | 0.715 | 0.534 | 0.278 | 0.102 | 0.149 | 0.024 |
| Naive Bayes | 0.610 | 0.604 | 0.316 | 0.510 | 0.391 | 0.134 |
| Random Forest | 0.715 | 0.831 | 0.214 | 0.061 | 0.095 | -0.019 |
| XGBoost | 0.795 | 0.811 | 0.595 | 0.510 | 0.549 | 0.420 |

---

## Observations

- XGBoost achieved the highest overall performance with the best accuracy and balanced precision-recall performance.
- Logistic Regression performed surprisingly well and achieved the highest MCC score.
- Random Forest achieved the highest AUC but performed poorly in recall due to class imbalance.
- kNN performed poorly due to high dimensional feature space after one-hot encoding.
- Naive Bayes showed moderate performance but struggled due to feature independence assumptions.

---

## Deployment

The application is deployed using Streamlit and allows:

- Uploading test dataset (CSV)
- Model selection from dropdown
- Display of evaluation metrics
- Confusion matrix and classification report
