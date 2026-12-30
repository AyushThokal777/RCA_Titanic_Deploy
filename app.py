"""Streamlit web application for Titanic Survival Prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from train_model import (
    DATA_PATH,
    FEATURE_COLUMNS,
    METRICS_PATH,
    MODEL_PATH,
    SUBMISSION_PATH,
    train_fallback_model,
)

st.set_page_config(
    page_title="Titanic Survival Prediction App",
    page_icon="🚢",
    layout="centered",
)

PCLASS_OPTIONS = {
    "1st Class (Upper)": 1,
    "2nd Class (Middle)": 2,
    "3rd Class (Lower)": 3,
}
EMBARKED_OPTIONS = {
    "Southampton (S)": "S",
    "Cherbourg (C)": "C",
    "Queenstown (Q)": "Q",
}
CLASS_LABELS = {
    0: "Did Not Survive (0)",
    1: "Survived (1)",
}


@st.cache_resource
def load_model():
    """Load serialized model.pkl or fall back to training from titanic_train.csv."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:
            pass

    if DATA_PATH.exists():
        return train_fallback_model(DATA_PATH)

    return None


@st.cache_data
def load_metrics() -> dict | None:
    """Load precomputed model comparison metrics if available."""
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_data
def load_submission_overview(path: Path = SUBMISSION_PATH) -> pd.DataFrame | None:
    """Load the user-provided gender_submission.csv file."""
    if path.exists():
        return pd.read_csv(path)
    return None


model = load_model()
metrics_summary = load_metrics()
submission_df = load_submission_overview()

if model is None:
    st.error(
        "Could not load `model.pkl` or find `titanic_train.csv` for fallback training. "
        "Please run `python train_model.py` first."
    )
    st.stop()

st.title("🚢 Titanic Survival Prediction App")
st.markdown(
    "Predict passenger survival probability using an industry-benchmarked "
    "scikit-learn pipeline trained on the Titanic dataset and paired with "
    "`gender_submission.csv`."
)

st.subheader("Enter Passenger Details")

col1, col2, col3 = st.columns(3)
with col1:
    pclass_label = st.selectbox(
        "Passenger Class",
        options=list(PCLASS_OPTIONS.keys()),
        index=2,
        help="Ticket class (1st = Upper, 2nd = Middle, 3rd = Lower)",
    )
with col2:
    sex = st.selectbox(
        "Sex",
        options=["female", "male"],
        index=0,
        help="Passenger biological sex",
    )
with col3:
    age = st.number_input(
        "Age (Years)",
        min_value=0.5,
        max_value=90.0,
        value=29.0,
        step=1.0,
        help="Passenger age in years",
    )

col4, col5, col6, col7 = st.columns(4)
with col4:
    sibsp = st.number_input(
        "Siblings / Spouses",
        min_value=0,
        max_value=8,
        value=0,
        step=1,
        help="Number of siblings or spouses aboard (SibSp)",
    )
with col5:
    parch = st.number_input(
        "Parents / Children",
        min_value=0,
        max_value=6,
        value=0,
        step=1,
        help="Number of parents or children aboard (Parch)",
    )
with col6:
    fare = st.number_input(
        "Fare ($)",
        min_value=0.0,
        max_value=550.0,
        value=32.0,
        step=1.0,
        help="Passenger ticket fare",
    )
with col7:
    embarked_label = st.selectbox(
        "Embarked Port",
        options=list(EMBARKED_OPTIONS.keys()),
        index=0,
        help="Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)",
    )

if st.button("Predict Survival", type="primary", width="stretch"):
    input_df = pd.DataFrame(
        [
            {
                "Pclass": PCLASS_OPTIONS[pclass_label],
                "Age": float(age),
                "SibSp": int(sibsp),
                "Parch": int(parch),
                "Fare": float(fare),
                "Sex": sex,
                "Embarked": EMBARKED_OPTIONS[embarked_label],
            }
        ],
        columns=FEATURE_COLUMNS,
    )

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    st.divider()
    if prediction == 1:
        st.success("### Prediction: **Survived (1)**")
        st.write("The model predicts a high likelihood of passenger survival.")
    else:
        st.error("### Prediction: **Did Not Survive (0)**")
        st.write("The model predicts a higher risk of non-survival for this profile.")

    st.subheader("Prediction Probability")
    for cls, prob in zip(model.classes_, probabilities):
        label = CLASS_LABELS.get(int(cls), str(cls))
        st.write(f"**{label}**: {prob * 100:.1f}%")
        st.progress(float(prob))

with st.expander("📊 Model Benchmark & `gender_submission.csv` Insights"):
    if metrics_summary and "leaderboard" in metrics_summary:
        st.markdown(f"**Selected Model:** `{metrics_summary['best_model']}`")
        leaderboard_df = pd.DataFrame(metrics_summary["leaderboard"])
        st.dataframe(leaderboard_df, width="stretch", hide_index=True)
    else:
        st.info("Run `python train_model.py` to generate the full model comparison table.")

    if submission_df is not None:
        st.markdown("**Provided Baseline (`gender_submission.csv`)**")
        m1, m2, m3 = st.columns(3)
        m1.metric("Test Records", len(submission_df))
        m2.metric("Predicted Survived", int(submission_df["Survived"].sum()))
        m3.metric(
            "Baseline Survival Rate",
            f"{submission_df['Survived'].mean() * 100:.1f}%",
        )
        st.dataframe(submission_df.head(10), width="stretch", hide_index=True)

with st.sidebar:
    st.header("About")
    best_model_name = (
        metrics_summary["best_model"]
        if metrics_summary and "best_model" in metrics_summary
        else "Random Forest / Gradient Boosting Pipeline"
    )
    st.markdown(
        "This app deploys the winning classifier from "
        "`Industry Algorithm Selection & Local Deployment.ipynb`.\n\n"
        f"- **Selected Model:** `{best_model_name}`\n"
        "- **Features:** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`\n"
        "- **Target:** `Survived` (`0` = No, `1` = Yes)\n"
        "- **Training Dataset:** `titanic_train.csv` (891 records)\n"
        "- **Submission File:** `gender_submission.csv` (418 records)\n\n"
        "Source code & deployment guide: "
        "[AyushThokal777/RCA_Titanic_Deploy](https://github.com/AyushThokal777/RCA_Titanic_Deploy)"
    )
