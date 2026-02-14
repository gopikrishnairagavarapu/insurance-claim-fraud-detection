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

## Observations on Model Performance

| ML Model Name | Observation about Model Performance |
|---------------|--------------------------------------|
| Logistic Regression | Logistic Regression performed strongly with balanced performance across metrics. It achieved high recall (0.612), meaning it detected more fraud cases compared to most other models. It also obtained one of the highest MCC scores (0.422), indicating good overall classification quality despite class imbalance. |
| Decision Tree | The Decision Tree showed moderate performance but slightly lower AUC (0.672) compared to Logistic Regression. It demonstrated reasonable accuracy but lower recall, suggesting some overfitting and weaker generalization capability. |
| kNN | The k-Nearest Neighbors model performed poorly, particularly in detecting fraud cases (Recall = 0.102). This is likely due to the high dimensional feature space created after one-hot encoding, which negatively affects distance-based algorithms because of the curse of dimensionality. |
| Naive Bayes | Naive Bayes achieved moderate recall but lower overall accuracy and MCC. Its assumption of feature independence and Gaussian distribution may not hold true for this dataset, which contains correlated financial and categorical features. |
| Random Forest (Ensemble) | Random Forest achieved the highest AUC (0.831), indicating strong probability ranking capability. However, it performed poorly in recall at the default classification threshold, missing many fraud cases. This suggests that threshold tuning could improve its performance. |
| XGBoost (Ensemble) | XGBoost delivered the best overall performance with the highest accuracy (0.795) and strong precision (0.595). It provided a balanced trade-off between precision and recall and achieved a high MCC score (0.420), making it the most reliable model for fraud detection in this dataset. |

---

## Deployment

The application is deployed using Streamlit and allows:

- Uploading test dataset (CSV)
- Model selection from dropdown
- Display of evaluation metrics
- Confusion matrix and classification report
