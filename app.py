import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import roc_curve, auc

st.set_page_config(page_title="Breast Cancer Predictor", layout="wide")

data = load_breast_cancer()
feature_names = data.feature_names

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

st.title("Breast Cancer Prediction Dashboard")

st.sidebar.header("Enter Feature Values")

user_input = []
for feature in feature_names[:10]:
    value = st.sidebar.number_input(feature, value=0.0)
    user_input.append(value)

while len(user_input) < len(feature_names):
    user_input.append(0)

user_input = np.array(user_input).reshape(1, -1)

if st.button("Predict"):

    prediction = model.predict(user_input)
    probability = model.predict_proba(user_input)

    col1, col2 = st.columns(2)

    if prediction[0] == 1:
        col1.success("Prediction: Benign (Non-Cancerous)")
    else:
        col1.error("Prediction: Malignant (Cancerous)")

    col2.metric("Confidence", f"{max(probability[0])*100:.2f}%")

    st.subheader("Prediction Probability")

    prob_df = pd.DataFrame({
        "Class": ["Malignant", "Benign"],
        "Probability": probability[0]
    })

    fig_prob, ax_prob = plt.subplots()
    ax_prob.bar(prob_df["Class"], prob_df["Probability"])
    ax_prob.set_ylim(0, 1)
    ax_prob.set_ylabel("Probability")
    st.pyplot(fig_prob)

    st.markdown("---")

    st.header("Model Dashboard")

    col3, col4 = st.columns(2)

    importance = model.coef_[0]
    sorted_idx = np.argsort(np.abs(importance))[::-1][:10]

    fig1, ax1 = plt.subplots(figsize=(6,5))
    ax1.barh(np.array(feature_names)[sorted_idx], importance[sorted_idx])
    ax1.invert_yaxis()
    ax1.set_title("Top 10 Important Features")
    col3.pyplot(fig1)

    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    fig2, ax2 = plt.subplots()
    sns.countplot(x='target', data=df, ax=ax2)
    ax2.set_xticklabels(["Malignant", "Benign"])
    ax2.set_title("Cancer Class Distribution")
    col4.pyplot(fig2)

    st.subheader("ROC Curve")

    y_prob_full = model.predict_proba(data.data)[:, 1]
    fpr, tpr, _ = roc_curve(data.target, y_prob_full)
    roc_auc = auc(fpr, tpr)

    fig3, ax3 = plt.subplots()
    ax3.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax3.plot([0,1], [0,1])
    ax3.set_xlabel("False Positive Rate")
    ax3.set_ylabel("True Positive Rate")
    ax3.legend()
    st.pyplot(fig3)