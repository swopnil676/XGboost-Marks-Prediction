import streamlit as st
import pandas as pd
import joblib
import os

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="Student Marks Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# Custom styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 0%, rgba(99, 102, 241, 0.16), transparent 28%),
            radial-gradient(circle at 95% 10%, rgba(14, 165, 233, 0.10), transparent 25%),
            #0b1020;
        color: #eef2ff;
    }

    [data-testid="stSidebar"] {
        background: #10182b;
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    .hero {
        padding: 28px 30px;
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 22px;
        background: linear-gradient(120deg, rgba(30, 41, 75, 0.96), rgba(17, 32, 55, 0.92));
        margin-bottom: 24px;
    }

    .eyebrow {
        color: #a5b4fc;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.13em;
        text-transform: uppercase;
        margin-bottom: 10px;
    }

    .hero h1 {
        font-family: 'Space Grotesk', sans-serif;
        color: #f8fafc;
        font-size: clamp(2rem, 4vw, 3rem);
        line-height: 1.1;
        margin: 0 0 12px 0;
    }

    .hero p {
        color: #cbd5e1;
        font-size: 1rem;
        margin: 0;
        max-width: 720px;
    }

    .section-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.25rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 8px 0 4px 0;
    }

    .muted {
        color: #94a3b8;
        font-size: 0.9rem;
    }

    .result-card {
        background: linear-gradient(135deg, rgba(49, 46, 129, 0.48), rgba(15, 118, 110, 0.25));
        border: 1px solid rgba(129, 140, 248, 0.35);
        border-radius: 20px;
        padding: 24px;
        min-height: 190px;
    }

    .result-label {
        color: #c7d2fe;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
    }

    .result-value {
        color: #ffffff;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 3.2rem;
        font-weight: 700;
        line-height: 1.2;
        margin: 12px 0 8px 0;
    }

    .result-caption {
        color: #cbd5e1;
        font-size: 0.9rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(30, 41, 59, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.16);
        padding: 16px;
        border-radius: 16px;
    }

    div[data-testid="stMetricLabel"] {
        color: #a5b4fc;
    }

    .info-card {
        background: rgba(30, 41, 59, 0.55);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 18px;
        height: 100%;
    }

    .stButton > button {
        width: 100%;
        border: 0;
        border-radius: 12px;
        padding: 0.75rem 1rem;
        color: white;
        font-weight: 700;
        background: linear-gradient(90deg, #6366f1, #0ea5e9);
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        border: 0;
        filter: brightness(1.12);
        transform: translateY(-1px);
    }

    div[data-testid="stAlert"] {
        border-radius: 12px;
    }

    hr {
        border-color: rgba(148, 163, 184, 0.16);
    }
    </style>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# Load trained model
# ---------------------------------------------------------
MODEL_PATH = "best_xgboost_model.pkl"

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.error(
        f"Model file not found: `{MODEL_PATH}`. "
        "Place best_xgboost_model.pkl in the same folder as app.py."
    )
    st.stop()

try:
    model = load_model(MODEL_PATH)
except Exception as error:
    st.error(f"Unable to load the model: {error}")
    st.stop()

# Verify the model's expected feature order.
expected_features = ["number_courses", "time_study"]
model_features = list(getattr(model, "feature_names_in_", expected_features))

if model_features != expected_features:
    st.error(
        "The model feature names/order do not match this app. "
        f"Expected {expected_features}, but model has {model_features}."
    )
    st.stop()

# ---------------------------------------------------------
# Header
# ---------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Machine Learning • Regression</div>
        <h1>Student Marks Predictor 🎓</h1>
        <p>
            Estimate a student's marks using study time and the number of courses.
            Enter the details below and let the trained XGBoost model generate a prediction.
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------------
# Sidebar inputs
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("## 🎯 Prediction Inputs")
    st.caption("Enter the student's study details.")

    number_courses = st.slider(
        "Number of Courses",
        min_value=3,
        max_value=8,
        value=5,
        step=1,
        help="The training dataset contains values from 3 to 8."
    )

    time_study = st.slider(
        "Daily Study Time (hours)",
        min_value=0.1,
        max_value=8.0,
        value=4.0,
        step=0.1,
        help="The training dataset study-time range is approximately 0.096 to 7.957 hours."
    )

    st.markdown("---")
    predict_button = st.button("✨ Predict Student Marks", use_container_width=True)

    st.markdown("---")
    st.markdown("### 🤖 Model Information")
    st.write("**Algorithm:** Tuned XGBoost Regressor")
    st.write("**Task:** Regression")
    st.write("**Target:** Marks")
    st.caption("Predictions are generated by your saved model.")

# ---------------------------------------------------------
# Main dashboard
# ---------------------------------------------------------
left, right = st.columns([1.05, 0.95], gap="large")

with left:
    st.markdown('<div class="section-title">Student Details</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Review the values selected in the sidebar.</div>',
        unsafe_allow_html=True
    )
    st.write("")

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Number of Courses", f"{number_courses}")
    with c2:
        st.metric("Study Time", f"{time_study:.1f} hrs/day")

    st.markdown(
        """
        <div class="info-card">
            <div style="color:#a5b4fc;font-weight:700;margin-bottom:8px;">HOW IT WORKS</div>
            <div style="color:#e2e8f0;line-height:1.65;">
                The app sends these two input features to your trained XGBoost
                regression model. The model returns an estimated marks value.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with right:
    st.markdown('<div class="section-title">Prediction Result</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">Your model output will appear here.</div>',
        unsafe_allow_html=True
    )
    st.write("")

    if "prediction" not in st.session_state:
        st.markdown(
            """
            <div class="result-card">
                <div class="result-label">Predicted Marks</div>
                <div class="result-value">--</div>
                <div class="result-caption">Select the inputs and click Predict Student Marks.</div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        prediction = st.session_state["prediction"]
        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-label">Predicted Marks</div>
                <div class="result-value">{prediction:.2f}</div>
                <div class="result-caption">Estimated marks from the tuned XGBoost model.</div>
            </div>
            """,
            unsafe_allow_html=True
        )

if predict_button:
    input_data = pd.DataFrame(
        [[number_courses, time_study]],
        columns=expected_features
    )

    try:
        prediction = float(model.predict(input_data)[0])
        st.session_state["prediction"] = prediction
        st.session_state["last_input"] = {
            "number_courses": number_courses,
            "time_study": time_study
        }
        st.rerun()
    except Exception as error:
        st.error(f"Prediction failed: {error}")

# ---------------------------------------------------------
# Feature importance
# ---------------------------------------------------------
st.markdown("---")
st.markdown('<div class="section-title">Model Feature Importance</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="muted">Relative importance values reported by the trained XGBoost model.</div>',
    unsafe_allow_html=True
)

try:
    importance = getattr(model, "feature_importances_", None)

    if importance is not None and len(importance) == len(expected_features):
        importance_df = pd.DataFrame({
            "Feature": expected_features,
            "Importance": importance
        }).sort_values("Importance", ascending=True)

        st.bar_chart(
            importance_df.set_index("Feature"),
            horizontal=True,
            use_container_width=True
        )
    else:
        st.info("Feature importance is not available for this saved model.")
except Exception:
    st.info("Could not display feature importance for this model.")

# ---------------------------------------------------------
# Footer / note
# ---------------------------------------------------------
st.markdown("---")
st.caption(
    "Note: This prediction is an estimate based on patterns learned from the training data. "
    "It should not be treated as a guaranteed academic result."
)
st.caption("Built with Streamlit • Powered by XGBoost")
