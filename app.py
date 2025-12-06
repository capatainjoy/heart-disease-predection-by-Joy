import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

# ----------------- PAGE CONFIG -----------------
st.set_page_config(
    page_title="Heart Disease Risk Prediction",
    page_icon="❤️",
    layout="wide"
)

# ----------------- INLINE CSS (UNIQUE UI + ANIMATION) -----------------
custom_css = """
<style>
/* Page background */
body {
    background: radial-gradient(circle at top, #020617 0, #020617 35%, #020617 100%);
    color: #e5e7eb;
    font-family: "Poppins", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
}

/* Main container */
.block-container {
    max-width: 1100px !important;
    padding-top: 1.8rem !important;
}

/* Floating glow behind header */
.hero-glow {
    position: relative;
    margin-bottom: 1.5rem;
}
.hero-glow::before {
    content: "";
    position: absolute;
    inset: -40px 10%;
    background:
      radial-gradient(circle at top left, rgba(56,189,248,0.22), transparent 60%),
      radial-gradient(circle at top right, rgba(251,113,133,0.22), transparent 60%);
    filter: blur(14px);
    opacity: 0.9;
    z-index: -1;
}

/* Glass card wrapper */
.app-card {
    background: linear-gradient(135deg, rgba(15,23,42,0.98), rgba(15,23,42,0.96));
    border-radius: 22px;
    padding: 1.8rem 2rem 1.8rem 2rem;
    border: 1px solid rgba(148,163,184,0.35);
    box-shadow:
      0 22px 60px rgba(15,23,42,0.95),
      0 0 0 1px rgba(148,163,184,0.2);
    backdrop-filter: blur(18px);
}

/* Animated gradient bar */
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.35rem 1.2rem;
    border-radius: 999px;
    font-size: 0.8rem;
    letter-spacing: 0.03em;
    text-transform: uppercase;
    background: linear-gradient(90deg, #22c55e, #0ea5e9, #a855f7, #f97316);
    background-size: 300% 300%;
    animation: pillGlow 6s ease infinite;
    color: white;
    box-shadow: 0 12px 30px rgba(56,189,248,0.35);
}
.hero-pill span {
    font-size: 1rem;
}

/* Title */
.app-title {
    font-size: 2.25rem;
    font-weight: 700;
    margin-top: 0.9rem;
    margin-bottom: 0.15rem;
    background: linear-gradient(90deg, #22c55e, #a855f7, #fb923c);
    -webkit-background-clip: text;
    color: transparent;
}
.app-subtitle {
    font-size: 0.95rem;
    color: #9ca3af;
}

/* Sections */
.section-title {
    font-size: 1.02rem;
    font-weight: 600;
    margin: 1.1rem 0 0.6rem 0;
    color: #e5e7eb;
}

/* Tiny hint above each field */
.field-hint {
    font-size: 0.7rem;
    color: #9ca3af;
    margin-bottom: 0.18rem;
}

/* Streamlit default widgets overrides (soft glass look) */
.stNumberInput > div, .stSelectbox > div {
    border-radius: 999px !important;
}
.stNumberInput input, .stSelectbox div[data-baseweb="select"] > div {
    border-radius: 999px !important;
}

/* Predict button */
.stButton>button {
    width: 100%;
    border-radius: 999px;
    padding: 0.85rem 1rem;
    font-weight: 600;
    border: none;
    background: linear-gradient(90deg, #22c55e, #14b8a6, #0ea5e9);
    background-size: 200% 200%;
    color: white;
    cursor: pointer;
    transition: transform 0.08s ease-out, box-shadow 0.08s ease-out, filter 0.1s ease-out, background-position 3s ease;
    box-shadow: 0 18px 40px rgba(34,197,94,0.45);
}
.stButton>button:hover {
    transform: translateY(-1px) scale(1.01);
    filter: brightness(1.04);
    background-position: 100% 0;
}
.stButton>button:active {
    transform: translateY(1px) scale(0.985);
    box-shadow: 0 10px 26px rgba(34,197,94,0.5);
}

/* Result cards */
.result-box {
    border-radius: 18px;
    padding: 1.15rem 1.4rem;
    margin-top: 1.1rem;
    border: 1px solid rgba(148,163,184,0.4);
    position: relative;
    overflow: hidden;
}
.result-box::before {
    content: "";
    position: absolute;
    inset: -40%;
    opacity: 0.18;
    background: radial-gradient(circle at 10% 0, rgba(244,244,245,0.9), transparent 60%);
    transform: translate3d(0,0,0);
}
.result-danger {
    background: radial-gradient(circle at top left, rgba(248,113,113,0.3), rgba(15,23,42,0.98));
    border-color: rgba(248,113,113,0.65);
}
.result-safe {
    background: radial-gradient(circle at top left, rgba(34,197,94,0.25), rgba(15,23,42,0.98));
    border-color: rgba(34,197,94,0.6);
}
.result-title {
    font-size: 1.02rem;
    font-weight: 600;
    margin-bottom: 0.25rem;
    position: relative;
    z-index: 2;
}
.result-text {
    font-size: 0.9rem;
    position: relative;
    z-index: 2;
}
.result-prob {
    font-size: 0.9rem;
    margin-top: 0.2rem;
    position: relative;
    z-index: 2;
}
.result-note {
    font-size: 0.8rem;
    margin-top: 0.45rem;
    position: relative;
    z-index: 2;
}

/* Footer */
.footer {
    margin-top: 1.6rem;
    text-align: center;
    font-size: 0.75rem;
    color: #6b7280;
}
.footer span {
    color: #f97316;
    font-weight: 600;
}

/* Simple keyframes */
@keyframes pillGlow {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
</style>
"""
st.markdown(custom_css, unsafe_allow_html=True)

# ----------------- MODEL LOADER -----------------
@st.cache_resource
def load_model():
    """
    Load trained pipeline/model.
    Try a few common filenames.
    """
    candidates = [
        "heart_pipeline.pkl",    # pipeline with preprocessing + model
        "Model (8).pkl",
        "Model (6).pkl",
        "model.pkl"
    ]
    for name in candidates:
        if os.path.exists(name):
            with open(name, "rb") as f:
                return pickle.load(f)
    raise FileNotFoundError(
        "No model file found. Place 'heart_pipeline.pkl' or 'Model (8).pkl' in the same folder as app.py."
    )

try:
    model = load_model()
except Exception as e:
    model = None
    st.error(f"⚠️ Error loading model: {e}")

# ----------------- HEADER -----------------
st.markdown(
    """
<div class="hero-glow">
  <div class="app-card">
    <div style="text-align:center;">
      <div class="hero-pill">
        <span>❤️</span> Heart Disease Risk • ML Powered
      </div>
      <h1 class="app-title">Heart Disease Risk Prediction</h1>
      <p class="app-subtitle">
        Enter patient details to estimate heart disease risk using a trained machine learning model.
        This interface is for educational support only, not for clinical diagnosis.
      </p>
    </div>
""",
    unsafe_allow_html=True,
)

# ----------------- INPUT FORM -----------------
st.markdown('<div class="section-title">Patient Details</div>', unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown('<div class="field-hint">Age (years)</div>', unsafe_allow_html=True)
    age = st.number_input("", min_value=1, max_value=120, value=50, step=1, key="age")

    st.markdown('<div class="field-hint">Sex</div>', unsafe_allow_html=True)
    sex_label = st.selectbox(" ", ["Male", "Female"], index=0, key="sex")
    sex = 1 if sex_label == "Male" else 0

    st.markdown('<div class="field-hint">Fasting Blood Sugar > 120 mg/dl</div>', unsafe_allow_html=True)
    fbs_label = st.selectbox("  ", ["No (0)", "Yes (1)"], index=0, key="fbs")
    fbs = 1 if "Yes" in fbs_label else 0

with c2:
    st.markdown('<div class="field-hint">Chest Pain Type (cp)</div>', unsafe_allow_html=True)
    cp_label = st.selectbox(
        "   ",
        [
            "0 - Typical angina",
            "1 - Atypical angina",
            "2 - Non-anginal pain",
            "3 - Asymptomatic",
        ],
        index=1,
        key="cp",
    )
    cp = int(cp_label.split(" ")[0])

    st.markdown('<div class="field-hint">Resting Blood Pressure (trestbps)</div>', unsafe_allow_html=True)
    trestbps = st.number_input("    ", min_value=70, max_value=250, value=130, step=1, key="trestbps")

    st.markdown('<div class="field-hint">Cholesterol (chol, mg/dl)</div>', unsafe_allow_html=True)
    chol = st.number_input("     ", min_value=80, max_value=700, value=230, step=1, key="chol")

with c3:
    st.markdown('<div class="field-hint">Resting ECG (restecg)</div>', unsafe_allow_html=True)
    restecg_label = st.selectbox(
        "      ",
        [
            "0 - Normal",
            "1 - ST-T wave abnormality",
            "2 - Left ventricular hypertrophy",
        ],
        index=0,
        key="restecg",
    )
    restecg = int(restecg_label.split(" ")[0])

    st.markdown('<div class="field-hint">Max Heart Rate (thalach)</div>', unsafe_allow_html=True)
    thalach = st.number_input("       ", min_value=60, max_value=250, value=150, step=1, key="thalach")

    st.markdown('<div class="field-hint">Exercise-induced Angina (exang)</div>', unsafe_allow_html=True)
    exang_label = st.selectbox("        ", ["0 - No", "1 - Yes"], index=0, key="exang")
    exang = int(exang_label.split(" ")[0])

st.markdown('<div class="section-title">Additional Parameters</div>', unsafe_allow_html=True)

c4, c5, c6 = st.columns(3)

with c4:
    st.markdown('<div class="field-hint">ST Depression (oldpeak)</div>', unsafe_allow_html=True)
    oldpeak = st.number_input(
        "         ", min_value=0.0, max_value=10.0, value=1.0, step=0.1, format="%.1f", key="oldpeak"
    )

with c5:
    st.markdown('<div class="field-hint">Slope of ST Segment (slope)</div>', unsafe_allow_html=True)
    slope_label = st.selectbox(
        "          ",
        [
            "0 - Upsloping",
            "1 - Flat",
            "2 - Downsloping",
        ],
        index=1,
        key="slope",
    )
    slope = int(slope_label.split(" ")[0])

with c6:
    st.markdown('<div class="field-hint">Number of Major Vessels (ca)</div>', unsafe_allow_html=True)
    ca = st.selectbox("           ", [0, 1, 2, 3, 4], index=0, key="ca")

st.markdown('<div class="field-hint">Thalassemia (thal)</div>', unsafe_allow_html=True)
thal_label = st.selectbox(
    "            ",
    [
        "1 - Normal",
        "2 - Fixed defect",
        "3 - Reversible defect",
    ],
    index=2,
    key="thal",
)
thal = int(thal_label.split(" ")[0])

st.write("")  # small spacer

# ----------------- PREDICT BUTTON -----------------
predict_button = st.button("🔍 Predict Heart Disease Risk")

# ----------------- PREDICTION LOGIC -----------------
if predict_button:
    if model is None:
        st.error("Model is not loaded. Please check the model file path.")
    else:
        # Create DataFrame with the SAME column names used for training
        data_dict = {
            "age": age,
            "sex": sex,
            "cp": cp,
            "trestbps": trestbps,
            "chol": chol,
            "fbs": fbs,
            "restecg": restecg,
            "thalach": thalach,
            "exang": exang,
            "oldpeak": oldpeak,
            "slope": slope,
            "ca": ca,
            "thal": thal,
        }
        X = pd.DataFrame([data_dict])

        try:
            y_pred = model.predict(X)[0]

            prob_1 = None
            if hasattr(model, "predict_proba"):
                prob_1 = float(model.predict_proba(X)[0][1])

            # ---------- Build HTML WITHOUT LEADING SPACES (important!) ----------
            if y_pred == 1:
                # High risk
                result_html = (
                    "<div class='result-box result-danger'>"
                    "<p class='result-title'>⚠️ High Risk / Heart Disease Likely</p>"
                    "<p class='result-text'>"
                    "The model estimates that this patient is likely to have heart disease."
                    "</p>"
                )
                if prob_1 is not None:
                    result_html += (
                        "<p class='result-prob'>Estimated probability of heart disease: "
                        f"<strong>{prob_1 * 100:.1f}%</strong></p>"
                    )
                result_html += (
                    "<p class='result-note' style='color:#fecaca;'>"
                    "⚠️ This is an ML-based estimate and <strong>not</strong> a medical diagnosis. "
                    "Always consult a certified medical professional for clinical decisions."
                    "</p>"
                    "</div>"
                )
            else:
                # Low risk
                result_html = (
                    "<div class='result-box result-safe'>"
                    "<p class='result-title'>✅ Low Risk / Heart Disease Unlikely</p>"
                    "<p class='result-text'>"
                    "The model estimates that this patient is unlikely to have heart disease."
                    "</p>"
                )
                if prob_1 is not None:
                    result_html += (
                        "<p class='result-prob'>Estimated probability of heart disease: "
                        f"<strong>{prob_1 * 100:.1f}%</strong></p>"
                    )
                result_html += (
                    "<p class='result-note' style='color:#bbf7d0;'>"
                    "ℹ️ This is only a prediction based on historical data and cannot replace medical advice. "
                    "Regular checkups and a healthy lifestyle are still important."
                    "</p>"
                    "</div>"
                )

            # Render HTML (no more raw <p> showing)
            st.markdown(result_html, unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Error while predicting: {e}")

# ----------------- FOOTER -----------------
st.markdown(
    """
    <div class="footer">
        <p>ML-based heart disease risk prediction interface • <span>Created by JOY</span></p>
    </div>
  </div> <!-- close app-card -->
</div>     <!-- close hero-glow -->
""",
    unsafe_allow_html=True,
)
