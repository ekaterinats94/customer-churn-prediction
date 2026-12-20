"""Local Streamlit dashboard for customer churn analysis and prediction."""

import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from src.example_profiles import EXAMPLE_PROFILES
from src.prediction import feature_schema, predict_customer
from src.train_model import evaluate


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "telco_churn_cleaned.csv"
# An optional override supports a model stored outside the project folder.
MODEL_PATH = Path(os.environ.get(
    "CHURN_MODEL_PATH", str(ROOT / "models" / "churn_model.joblib")
)).expanduser()

st.set_page_config(page_title="Customer Churn Insights", page_icon="📊", layout="wide")
sns.set_theme(style="whitegrid")


@st.cache_data
def load_data(path, modified):
    """Cache the CSV until its modification time changes."""
    return pd.read_csv(path)


@st.cache_resource
def load_model(path, modified):
    """Load the trusted, already fitted pipeline once per file version."""
    return joblib.load(path)


def overview(data):
    st.header("Business overview")
    st.caption("A descriptive view of the cleaned telecom customer dataset.")
    total = len(data)
    churned = int(data["Churn"].eq("Yes").sum())
    a, b, c = st.columns(3)
    a.metric("Customers", f"{total:,}")
    b.metric("Churn rate", f"{100 * churned / total:.1f}%")
    c.metric("Churned customers", f"{churned:,}")

    st.subheader("Explore churn patterns")
    choice = st.selectbox("Compare customers by", [
        "Contract type", "Tenure", "Monthly charges", "Technical support",
        "Internet service",
    ])
    column = {
        "Contract type": "Contract", "Tenure": "Tenure group",
        "Monthly charges": "Charge band", "Technical support": "TechSupport",
        "Internet service": "InternetService",
    }[choice]
    table = data.copy()
    # cut() turns continuous values into readable groups, as in the EDA report.
    if choice == "Tenure":
        table[column] = pd.cut(table["tenure"], [-1, 12, 24, 36, 48, 60, 72],
                               labels=["0–12", "13–24", "25–36", "37–48", "49–60", "61–72"])
    elif choice == "Monthly charges":
        table[column] = pd.cut(
            table["MonthlyCharges"], [0, 35, 50, 70, 100, float("inf")],
            labels=["Under 35", "35–under 50", "50–under 70", "70–under 100", "100+"],
            right=False,
        )
    table["churn_flag"] = table["Churn"].eq("Yes").astype(int)
    # groupby() collects customers in each group. size counts all customers,
    # and sum counts the 1s, which represent customers who churned.
    summary = table.groupby(column, observed=True, sort=True).agg(
        Customers=("churn_flag", "size"), Churned=("churn_flag", "sum")
    ).reset_index()
    summary["Churn rate (%)"] = 100 * summary["Churned"] / summary["Customers"]

    # Draw a bar for each calculated rate and label it with the group size.
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=summary, x="Churn rate (%)", y=column, order=summary[column].tolist(),
                color="#187C83", errorbar=None, ax=ax)
    ax.set(xlabel="Customers who churned (%)", ylabel="", title=f"Churn by {choice.lower()}")
    overall_rate = 100 * data["Churn"].eq("Yes").mean()
    ax.axvline(overall_rate, color="#B45309", linestyle="--", linewidth=1.5,
               label=f"Overall {overall_rate:.1f}%")
    ax.legend(loc="lower right")
    ax.set_xlim(0, max(30, summary["Churn rate (%)"].max() + 24))
    for bar, (_, row) in zip(ax.patches, summary.iterrows()):
        ax.text(bar.get_width() + 0.6, bar.get_y() + bar.get_height() / 2,
                f"{row['Churn rate (%)']:.1f}%  (n={int(row['Customers']):,})", va="center")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe(summary.style.format({"Churn rate (%)": "{:.1f}%"}), hide_index=True)

    high = summary.loc[summary["Churn rate (%)"].idxmax()]
    low = summary.loc[summary["Churn rate (%)"].idxmin()]
    st.subheader("Business interpretation")
    st.write(f"The highest observed rate was {high[column]} at "
             f"{high['Churn rate (%)']:.1f}% of {int(high['Customers']):,} customers. "
             f"The lowest was {low[column]} at {low['Churn rate (%)']:.1f}%.")
    suggestions = {
        "Contract type": "Consider testing renewal conversations or flexible contract offers.",
        "Tenure": "Consider testing onboarding check-ins for newer customers.",
        "Monthly charges": "Consider testing bill explanations and suitable plan reviews.",
        "Technical support": "Consider testing support onboarding for eligible customers.",
        "Internet service": "Investigate service experiences in the higher-rate group.",
    }
    st.write(suggestions[choice])
    st.info("These groups may differ in other ways. An observed association does not "
            "prove what causes churn. Test retention actions before wider rollout.")


def performance(data, model):
    st.header("Model performance")
    st.write("Logistic Regression is a simple, interpretable starting point for "
             "estimating the probability that a customer will churn.")
    if data is None or model is None:
        st.info("The cleaned dataset and fitted model are needed to display evaluation results.")
        return

    # Recreate the original held-out split. This does not fit or change the model.
    y = data["Churn"].map({"Yes": 1, "No": 0})
    X = data[list(model.feature_names_in_)]
    _, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    # The majority baseline always predicts the most common training class.
    majority = int(y_train.mode().iloc[0])
    baseline_predictions = [majority] * len(y_test)
    baseline_probabilities = [float(majority)] * len(y_test)
    scores = pd.DataFrame({
        "Logistic Regression": evaluate(y_test, predictions, probabilities),
        "Majority baseline": evaluate(y_test, baseline_predictions, baseline_probabilities),
    })
    st.caption(f"Original stratified test split, {len(y_test):,} customers. "
               "Metrics are calculated from the saved model.")
    st.dataframe(scores.style.format("{:.4f}"))
    st.write("Accuracy is the share correct. Precision is the share of flagged customers "
             "who churned. Recall is the share of churners found. F1 balances precision "
             "and recall. ROC-AUC measures how well probabilities rank customers.")
    st.subheader("Confusion matrix")
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 2.8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Stayed", "Churned"], yticklabels=["Stayed", "Churned"], ax=ax)
    ax.set(xlabel="Predicted", ylabel="Actual")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Top right shows false alarms. Bottom left shows missed churners.")
    st.info("This is one random test split from one dataset. The model can miss churners "
            "and may perform differently on newer customers. Excluding demographics "
            "does not guarantee fairness.")


def apply_example():
    """Copy the selected example into the input widgets before they render."""
    profile = EXAMPLE_PROFILES.get(st.session_state["profile_choice"])
    if profile:
        for name, value in profile.items():
            st.session_state[f"input_{name}"] = value


def mark_custom():
    """Mark a profile as custom when a user edits one of its fields."""
    st.session_state["profile_choice"] = "Custom"


def prediction_page(data, model):
    st.header("Customer churn prediction")
    st.write("Enter a customer profile to estimate their probability of churn.")
    if model is None:
        st.info("A fitted model is required for predictions.")
        return
    names, numeric, categories = feature_schema(model)
    groups = {
        "Customer profile": ["Partner", "Dependents", "tenure"],
        "Contract and billing": ["Contract", "PaperlessBilling", "PaymentMethod",
                                 "MonthlyCharges", "TotalCharges"],
        "Phone and internet": ["PhoneService", "MultipleLines", "InternetService"],
        "Additional services": ["OnlineSecurity", "OnlineBackup", "DeviceProtection",
                                "TechSupport", "StreamingTV", "StreamingMovies"],
    }
    if set(names) != {name for group in groups.values() for name in group}:
        st.error("This model has an unexpected feature schema. Check the saved pipeline.")
        return
    profile = st.selectbox("Start with an example", ["Custom", *EXAMPLE_PROFILES],
                           key="profile_choice", on_change=apply_example)
    st.caption("Choose an example to fill all fields, or edit the fields to make it your own.")
    example = data.iloc[0].to_dict() if data is not None and len(data) else {}
    customer = {}
    for heading, fields in groups.items():
        st.subheader(heading)
        left, right = st.columns(2)
        for i, name in enumerate(fields):
            container = left if i % 2 == 0 else right
            label = {
                "tenure": "Tenure (months)", "MonthlyCharges": "Monthly charges",
                "TotalCharges": "Total charges", "PhoneService": "Phone service",
                "MultipleLines": "Multiple phone lines", "InternetService": "Internet service",
                "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                "DeviceProtection": "Device protection", "TechSupport": "Technical support",
                "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
                "PaperlessBilling": "Paperless billing", "PaymentMethod": "Payment method",
            }.get(name, name)
            key = f"input_{name}"
            if name in numeric:
                default = max(0, float(example.get(name, 0)))
                if key not in st.session_state:
                    st.session_state[key] = int(default) if name == "tenure" else default
                if name == "tenure":
                    customer[name] = container.number_input(label, min_value=0,
                                                            step=1, key=key, on_change=mark_custom)
                else:
                    customer[name] = container.number_input(label, min_value=0.0,
                                                            step=1.0, key=key, on_change=mark_custom)
            else:
                choices = categories[name]
                # Only offer service options consistent with the earlier selections.
                if name == "MultipleLines":
                    choices = [v for v in choices if (v == "No phone service") ==
                               (customer["PhoneService"] == "No")]
                if name in ("OnlineSecurity", "OnlineBackup", "DeviceProtection",
                            "TechSupport", "StreamingTV", "StreamingMovies"):
                    choices = [v for v in choices if (v == "No internet service") ==
                               (customer["InternetService"] == "No")]
                default = example.get(name)
                if key not in st.session_state:
                    st.session_state[key] = default if default in choices else choices[0]
                # Reset a dependent field if its service was changed.
                if st.session_state[key] not in choices:
                    st.session_state[key] = choices[0]
                customer[name] = container.selectbox(label, choices, key=key, on_change=mark_custom)
    clicked = st.button("Estimate churn", type="primary")
    if clicked or profile != "Custom":
        try:
            probability, label = predict_customer(customer, model)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.write("Predicted class", "Churned" if label == 1 else "Stayed")
        st.caption("This is a model estimate, not a certainty about an individual customer.")


st.title("Customer Churn & Business Insights")
st.caption("Explore telecom churn patterns and estimate customer risk with a fitted "
           "Logistic Regression model. Dataset source — "
           "[IBM Telco Customer Churn sample](https://github.com/IBM-Labs/telco-customer-churn-on-icp4d).")
st.sidebar.title("Navigation")
page = st.sidebar.radio("Section", ["Business overview", "Model performance", "Customer prediction"])
data = None
model = None
if DATA_PATH.is_file():
    try:
        data = load_data(str(DATA_PATH), DATA_PATH.stat().st_mtime_ns)
    except Exception as exc:
        st.warning(f"Could not load the cleaned dataset: {exc}")
else:
    st.warning("Cleaned dataset missing. Expected data/telco_churn_cleaned.csv.")
if MODEL_PATH.is_file():
    try:
        model = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception as exc:
        st.warning(f"Could not load the fitted model: {exc}")
else:
    st.warning("Model file missing. Save models/churn_model.joblib or set CHURN_MODEL_PATH.")

if page == "Business overview":
    if data is not None:
        overview(data)
elif page == "Model performance":
    performance(data, model)
else:
    prediction_page(data, model)
