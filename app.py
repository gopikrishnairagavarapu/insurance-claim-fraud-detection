import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)

st.set_page_config(page_title="Fraud Detection App", layout="wide")

st.title("Insurance Claim Fraud Detection")
st.write("Upload test dataset and select a model to evaluate performance.")

# Load models
models = {
    "Logistic Regression": joblib.load("model/logistic_model.pkl"),
    "Decision Tree": joblib.load("model/decision_tree_model.pkl"),
    "kNN": joblib.load("model/knn_model.pkl"),
    "Naive Bayes": joblib.load("model/naive_bayes_model.pkl"),
    "Random Forest": joblib.load("model/random_forest_model.pkl"),
    "XGBoost": joblib.load("model/xgboost_model.pkl")
}

scaler = joblib.load("model/scaler.pkl")

uploaded_file = st.file_uploader("Upload Test Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)

    st.write("Dataset Preview:")
    st.dataframe(data.head())

    model_name = st.selectbox("Select Model", list(models.keys()))
    model = models[model_name]

    if "fraud_reported" not in data.columns:
        st.error("Uploaded file must contain 'fraud_reported' column.")
    else:
        X = data.drop("fraud_reported", axis=1)
        y = data["fraud_reported"]

        # Scale only for required models
        if model_name in ["Logistic Regression", "kNN", "Naive Bayes"]:
            X = scaler.transform(X)

        y_pred = model.predict(X)
        y_prob = model.predict_proba(X)[:, 1]

        st.subheader("Model Performance Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric("Accuracy", round(accuracy_score(y, y_pred), 3))
        col2.metric("AUC", round(roc_auc_score(y, y_prob), 3))
        col3.metric("Precision", round(precision_score(y, y_pred), 3))

        col4, col5, col6 = st.columns(3)

        col4.metric("Recall", round(recall_score(y, y_pred), 3))
        col5.metric("F1 Score", round(f1_score(y, y_pred), 3))
        col6.metric("MCC", round(matthews_corrcoef(y, y_pred), 3))

        st.subheader("Confusion Matrix")
        st.write(confusion_matrix(y, y_pred))

        st.subheader("Classification Report")
        st.text(classification_report(y, y_pred))