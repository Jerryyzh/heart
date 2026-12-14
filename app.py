"""Run with streamlit run app.py. Only use a trusted local Joblib model."""
import joblib

import streamlit as st

try:
    model = joblib.load("heart_disease_model.joblib")
except FileNotFoundError:
    model = None

st.set_page_config(page_title="Sydän appi", page_icon="💙", layout="centered")

st.markdown("""
<style>
.stApp, [data-testid="stHeader"] {background:#f5f7fb;color:#162338;color-scheme:light}
.stMainBlockContainer, .block-container {max-width:944px;padding-top:4rem;padding-bottom:3rem}
h1.heart-title {display:flex;align-items:center;gap:12px;font:700 2.1rem/1.25 system-ui;
    letter-spacing:-.04em;padding:0 0 9px;color:#162338}
.heart-title svg {width:42px;height:42px;flex-shrink:0}
.intro {color:#46566c;line-height:1.5;margin-bottom:18px}
.notice {background:#fff8e6;border:1px solid #f1dfab;color:#66480d;padding:13px 18px;
    font-size:.925rem;border-radius:10px;display:flex;gap:12px;line-height:1.55}
.st-key-patient {background:white;border:1px solid #dde3ec;border-radius:14px;padding:24px 30px;
    box-shadow:0 2px 6px #21395706;color:#162338}
.st-key-patient h2 {font-size:1.32rem;color:#162338;padding:0;letter-spacing:-.025em}
.st-key-patient label p {color:#283951;font-weight:550;font-size:.9rem}
.st-key-patient [data-baseweb="input"], .st-key-patient [data-baseweb="select"] > div {
    border:1px solid #cbd4e1;background:white;color:#162338;border-radius:7px;min-height:42px}
.st-key-patient [data-baseweb="base-input"], .st-key-patient input,
.st-key-patient [data-testid="stNumberInput"] button {background:white;color:#283951}
.st-key-patient [data-baseweb="select"] svg {fill:#41536b}
.st-key-patient [data-testid="stButton"] button {background:white;color:#475972;border:0}
.st-key-patient [data-testid="stFormSubmitButton"] button {
    background:#205bd5;color:white;border:0;border-radius:8px;padding:10px 22px}
.st-key-patient [data-testid="stFormSubmitButton"] button:hover {background:#1647b4}
.st-key-patient button:focus-visible, .st-key-patient [data-baseweb="input"]:focus-within {
    outline:2px solid #2362df;outline-offset:2px}
@media(max-width:680px){.st-key-patient{padding:16px}.block-container{padding-inline:4%}}
</style>
<h1 class="heart-title"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 44 44"><path fill="#205bd5" d="M22 40C18 36 1 25 1 14 1 3 14-1 22 9 30-1 43 3 43 14 43 25 26 37 22 40Z"/><path d="M3 20h10l4-8 6 17 4-12 3 5h10" stroke="white" fill="none" stroke-width="2.6" stroke-linejoin="round"/></svg>Sydän appi</h1>
<div class="intro">Enter the patient characteristics below to obtain a model-estimated probability of heart disease.</div>
<div class="notice"><span aria-hidden="true">⚠</span><div><strong>Educational project only.</strong>
This model is not a diagnostic tool and must not be used to make medical decisions.</div></div>
""", unsafe_allow_html=True)


def reset_fields():
    for key in list(st.session_state):
        if key.startswith("field_"):
            del st.session_state[key]


with st.container(key="patient"):
    title, reset = st.columns([4, 1])
    title.markdown("## Patient information")
    reset.button("↺ Reset", on_click=reset_fields)

    with st.form("prediction_form", border=False):
        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age (years)", 28, 100, 50,
                key="field_age"
            )
            sex = st.selectbox(
                "Sex", ["Male", "Female"],
                key="field_sex"
            )
            cp = st.selectbox(
                "Chest pain type",
                [
                    "typical angina",
                    "atypical angina",
                    "non-anginal",
                    "asymptomatic"
                ],
                key="field_cp"
            )
            trestbps = st.number_input(
                "Resting blood pressure (mm Hg)",
                min_value=0, max_value=250, value=120,
                key="field_trestbps"
            )
            chol = st.number_input(
                "Cholesterol (mg/dL)",
                min_value=0, max_value=700, value=240,
                key="field_chol"
            )
            fbs = st.selectbox(
                "Fasting blood sugar > 120 mg/dL",
                [False, True],
                key="field_fbs"
            )
            restecg = st.selectbox(
                "Resting ECG",
                ["normal", "ST-T abnormality", "lv hypertrophy"],
                key="field_restecg"
            )

        with col2:
            thalch = st.number_input(
                "Maximum heart rate achieved",
                min_value=0, max_value=250, value=150,
                key="field_thalch"
            )
            exang = st.selectbox(
                "Exercise-induced angina", [False, True],
                key="field_exang"
            )
            oldpeak = st.number_input(
                "ST depression (oldpeak)",
                min_value=-5.0, max_value=10.0,
                value=0.0, step=0.1,
                key="field_oldpeak"
            )
            slope = st.selectbox(
                "ST segment slope",
                ["upsloping", "flat", "downsloping"],
                key="field_slope"
            )
            ca = st.selectbox(
                "Number of major vessels (ca)",
                [0, 1, 2, 3, "Unknown"],
                key="field_ca"
            )
            thal = st.selectbox(
                "Thalassemia (thal)",
                [
                    "normal",
                    "fixed defect",
                    "reversable defect",
                    "Unknown"
                ],
                key="field_thal"
            )

        st.divider()
        submitted = st.form_submit_button(
            "Predict probability",
            type="primary"
        )

    if submitted:
        st.subheader("Prediction result")
        if model is None:
            st.info("No probability is available. Place heart_disease_model.joblib beside app.py and try again.")
            st.stop()

        try:
            import numpy as np
            import pandas as pd

            # Match the feature names used when training the model
            patient = pd.DataFrame([{
                "age": age,
                "sex": sex,
                "cp": cp,
                "trestbps": np.nan if trestbps == 0 else trestbps,
                "chol": np.nan if chol == 0 else chol,
                "fbs": fbs,
                "restecg": restecg,
                "thalch": thalch,
                "exang": exang,
                "oldpeak": oldpeak,
                "slope": slope,
                "ca": np.nan if ca == "Unknown" else ca,
                "thal": np.nan if thal == "Unknown" else thal
            }])

            probability = model.predict_proba(patient)[0, 1]
            threshold = 0.40
            prediction = int(probability >= threshold)
            if prediction == 1:
                st.write("Model classification: Disease detected (1)")
            else:
                st.write("Model classification: Disease not detected (0)")

            st.subheader("Prediction result")
            st.metric(
                "Model-estimated probability of heart disease",
                f"{probability:.1%}"
            )

            st.caption(
                "This is a model output, not an individual's "
                "clinically established risk or a diagnosis."
            )            
                    

        except ImportError:
            st.error("Install joblib, pandas, numpy and the packages used to train the model.")
            st.stop()
        except Exception:
            st.error("Prediction failed. Check the model file and its training environment.")
            st.stop()



