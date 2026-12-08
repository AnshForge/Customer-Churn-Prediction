from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="ChurnGuard | Customer Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME / CUSTOM CSS
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --bg: #08111f;
        --panel: #101d2e;
        --panel-2: #14243a;
        --line: rgba(148, 163, 184, .16);
        --muted: #91a4bb;
        --text: #edf4fb;
        --teal: #43d9c5;
        --lime: #b7f36b;
        --blue: #78aaff;
        --red: #ff7185;
        --amber: #ffc66d;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 82% 0%, rgba(44, 112, 137, .16), transparent 28%),
            radial-gradient(circle at 0% 20%, rgba(76, 105, 180, .13), transparent 28%),
            var(--bg);
        color: var(--text);
    }

    /* Hide top navbar so it never overlaps headings */
    [data-testid="stHeader"] { display: none !important; }

    /* Static 20% / 80% sidebar & disabled collapse/drag */
    [data-testid="stSidebarHeader"],
    [data-testid="stSidebarCollapseButton"],
    [data-testid="stExpandSidebarButton"],
    [data-testid="collapsedControl"],
    [data-testid="stSidebarResizeHandle"],
    [data-testid="stSidebar"] [role="separator"] {
        display: none !important;
        pointer-events: none !important;
    }

    [data-testid="stSidebar"] {
        background: #0b1727;
        border-right: 1px solid var(--line);
        resize: none !important;
    }
    [data-testid="stSidebar"] * { color: var(--text); }

    @media (min-width: 769px) {
        [data-testid="stSidebar"] {
            width: 20vw !important;
            min-width: 240px !important;
            max-width: 20vw !important;
            flex: 0 0 20vw !important;
        }
        [data-testid="stMain"] {
            width: 80vw !important;
            flex: 1 1 80vw !important;
        }
    }

    /* Sidebar Navigation Buttons (matching Heart Disease structure, ChurnGuard colors) */
    [data-testid="stSidebar"] .stButton > button {
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.62rem 0.9rem !important;
        border-radius: 10px !important;
        font-weight: 500 !important;
        font-size: 0.92rem !important;
        border: 1px solid transparent !important;
        background: transparent !important;
        color: var(--muted) !important;
        box-shadow: none !important;
        transition: all 0.18s ease !important;
        min-height: 42px !important;
    }
    [data-testid="stSidebar"] .stButton > button > div {
        width: 100%;
        display: flex;
        justify-content: flex-start !important;
        align-items: center;
        gap: 8px;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        background: rgba(67, 217, 197, 0.10) !important;
        color: var(--text) !important;
        border-color: var(--line) !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #43d9c5, #b7f36b) !important;
        color: #071421 !important;
        font-weight: 700 !important;
        border: 0 !important;
        box-shadow: 0 6px 20px rgba(67, 217, 197, 0.22) !important;
    }
    [data-testid="stSidebar"] .stButton > button[kind="primary"] p,
    [data-testid="stSidebar"] .stButton > button[kind="primary"] span {
        color: #071421 !important;
    }
    .sb-info-row {
        display: flex;
        align-items: center;
        gap: 10px;
        padding: 7px 4px;
    }
    .sb-info-icon {
        width: 30px;
        height: 30px;
        border-radius: 8px;
        background: rgba(67, 217, 197, 0.10);
        border: 1px solid rgba(67, 217, 197, 0.25);
        display: flex;
        align-items: center;
        justify-content: center;
        color: var(--teal);
        flex-shrink: 0;
        font-size: 0.85rem;
    }
    .sb-info-title { font-size: 0.74rem; color: var(--muted) !important; line-height: 1.2; }
    .sb-info-val { font-size: 0.86rem; font-weight: 600; color: var(--text) !important; line-height: 1.3; }
    .sb-note-card {
        background: rgba(16, 29, 46, 0.88);
        border: 1px solid var(--line);
        border-radius: 12px;
        padding: 12px 14px;
        margin-top: 16px;
        font-size: 0.75rem;
        line-height: 1.45;
        color: var(--muted);
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -.035em;
        color: var(--text);
    }
    h1 { font-size: 2.35rem !important; }
    h2 { font-size: 1.55rem !important; }
    h3 { font-size: 1.12rem !important; }

    p, label, span, div { }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1440px; }

    .brand {
        display:flex; align-items:center; gap:11px;
        padding: 8px 2px 22px 2px;
    }
    .brand-mark {
        width:42px; height:42px; border-radius:14px;
        display:flex; align-items:center; justify-content:center;
        background: linear-gradient(135deg, #43d9c5, #a8ee79);
        color:#071421; font-size:22px; font-weight:900;
        box-shadow: 0 8px 28px rgba(67,217,197,.18);
    }
    .brand-name { font-family:'Space Grotesk'; font-weight:700; font-size:20px; line-height:1.1; }
    .brand-sub { color:var(--muted); font-size:10px; letter-spacing:.18em; margin-top:4px; }

    .eyebrow {
        color: var(--teal); text-transform: uppercase; letter-spacing: .18em;
        font-size: .72rem; font-weight: 700; margin-bottom: .55rem;
    }
    .hero {
        border:1px solid var(--line); border-radius:24px; padding:30px 32px;
        background: linear-gradient(115deg, rgba(20,36,58,.97), rgba(13,30,47,.90));
        position:relative; overflow:hidden; margin-bottom:22px;
    }
    .hero:after {
        content:""; position:absolute; width:280px; height:280px; right:-65px; top:-125px;
        border-radius:50%; border:1px solid rgba(67,217,197,.22);
        box-shadow: 0 0 0 28px rgba(67,217,197,.035), 0 0 0 58px rgba(67,217,197,.025);
    }
    .hero h1 { margin:0 0 10px 0; font-size:2.45rem !important; }
    .hero p { color:#a9bbce; max-width:720px; margin:0; line-height:1.65; }
    .hero-tag {
        display:inline-flex; align-items:center; gap:7px; margin-top:18px;
        padding:7px 11px; border:1px solid rgba(67,217,197,.28);
        border-radius:999px; color:#8de9dc; background:rgba(67,217,197,.07);
        font-size:.75rem; font-weight:600;
    }
    .dot { width:7px; height:7px; border-radius:50%; background:var(--lime); display:inline-block; }

    .metric-card {
        background:linear-gradient(145deg, rgba(20,36,58,.96), rgba(14,27,43,.96));
        border:1px solid var(--line); border-radius:17px; padding:18px 19px;
        min-height:116px;
    }
    .metric-label { color:var(--muted); font-size:.78rem; font-weight:600; }
    .metric-value { font-family:'Space Grotesk'; font-size:1.85rem; font-weight:700; margin-top:5px; color:var(--text); }
    .metric-foot { color:#71869e; font-size:.72rem; margin-top:2px; }

    .surface {
        background:rgba(16,29,46,.88); border:1px solid var(--line);
        border-radius:18px; padding:21px 22px; margin-bottom:16px;
    }
    .surface-title { font-family:'Space Grotesk'; font-size:1.08rem; font-weight:700; margin-bottom:5px; }
    .surface-caption { color:var(--muted); font-size:.82rem; line-height:1.55; }
    .pill {
        display:inline-block; padding:5px 9px; border-radius:999px; font-size:.7rem;
        font-weight:700; letter-spacing:.04em; background:rgba(67,217,197,.10);
        border:1px solid rgba(67,217,197,.25); color:#7de5d7;
    }
    .result {
        border-radius:20px; padding:24px; border:1px solid var(--line);
        background:linear-gradient(145deg, rgba(20,36,58,.98), rgba(11,25,40,.98));
    }
    .result-churn { border-color:rgba(255,113,133,.42); }
    .result-safe { border-color:rgba(67,217,197,.38); }
    .probability {
        font-family:'Space Grotesk'; font-size:3.15rem; font-weight:700; line-height:1.1;
        margin:8px 0;
    }
    .recommendation {
        border-left:3px solid var(--teal); background:rgba(67,217,197,.055);
        padding:12px 14px; border-radius:0 10px 10px 0; margin:9px 0;
        color:#c8d8e7; font-size:.88rem; line-height:1.5;
    }
    .small-note { color:#8094aa; font-size:.75rem; line-height:1.55; }
    .divider { border-top:1px solid var(--line); margin:17px 0; }
    div[data-testid="stForm"] {
        background:rgba(16,29,46,.72); border:1px solid var(--line);
        border-radius:18px; padding:20px;
    }
    .stButton > button, div[data-testid="stFormSubmitButton"] > button {
        border:0; border-radius:11px; min-height:46px; font-weight:700;
        background:linear-gradient(100deg, #43d9c5, #b7f36b); color:#071421;
        transition:all .18s ease;
    }
    .stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {
        box-shadow:0 8px 25px rgba(67,217,197,.2); transform:translateY(-1px); color:#071421;
    }
    input, textarea {
        background:#0d1b2c !important; color:#edf4fb !important;
    }
    [data-baseweb="select"] > div {
        background:#0d1b2c !important; border-color:rgba(148,163,184,.2) !important;
    }
    [data-testid="stMetric"] {
        background:rgba(16,29,46,.82); border:1px solid var(--line);
        border-radius:15px; padding:14px 16px;
    }
    [data-testid="stMetricLabel"] { color:var(--muted) !important; }
    [data-testid="stMetricValue"] { color:var(--text) !important; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; }
  /* Form labels - automatically adapt to Streamlit theme */
    [data-testid="stWidgetLabel"],
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        color: var(--text) !important;
        opacity: 1 !important;
        font-weight: 600 !important;
    }
    
    /* Helper text and captions */
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p {
        color: var(--muted) !important;
        opacity: 1 !important;
    }
    
    </style>
   
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MODEL ARTIFACT LOADING
# ============================================================
# ============================================================
# PROJECT PATHS
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent

MODEL_PATH = (
    PROJECT_DIR
    / "notebook"
    / "customer_churn_artifacts.pkl"
)

@st.cache_resource
def load_artifacts(path_string: str, modified_time: float):
    # Only load a trusted pickle/joblib file created by your own notebook.
    return joblib.load(path_string)


try:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Could not find model artifact at: {MODEL_PATH}"
        )
    artifacts = load_artifacts(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)

    required_keys = {
        "model",
        "scaler",
        "feature_columns",
        "numerical_columns",
        "binary_columns",
        "multi_category_columns",
    }
    missing_keys = required_keys.difference(artifacts.keys())
    if missing_keys:
        raise KeyError(
            "The saved artifact is missing: " + ", ".join(sorted(missing_keys))
            + ". Re-run the model-saving cell in your notebook."
        )

    model = artifacts["model"]
    scaler = artifacts["scaler"]
    feature_columns = list(artifacts["feature_columns"])
    numerical_columns = list(artifacts["numerical_columns"])
    binary_columns = list(artifacts["binary_columns"])
    multi_category_columns = list(artifacts["multi_category_columns"])

except Exception as exc:
    st.error("The model could not be loaded.")
    st.code(str(exc))
    st.info(
        "Check that notebook/customer_churn_artifacts.pkl exists and that "
        "you saved all six artifact keys from the notebook."
    )
    st.stop()


# ============================================================
# NOTEBOOK-MATCHED PREPROCESSING
# ============================================================

def preprocess_customer(customer: dict) -> pd.DataFrame:
    """
    Reproduce the notebook's training schema exactly.
    Encode categorical values against the saved training columns.
    """

    # Start with the customer's original input
    row = pd.DataFrame([customer])

    # Binary encoding
    row["Gender"] = row["Gender"].map({
        "Male": 1,
        "Female": 0
    })

    for col in binary_columns:
        if col != "Gender":
            row[col] = row[col].map({
                "Yes": 1,
                "No": 0
            })

    # Create every expected training feature explicitly.
    # This prevents single-row get_dummies() from dropping
    # valid categorical information.
    encoded = pd.DataFrame(
        0,
        index=[0],
        columns=feature_columns,
        dtype=int
    )

    # Assign binary features
    for col in binary_columns:
        encoded[col] = row[col].iloc[0]

    # Assign numerical features
    for col in numerical_columns:
        encoded[col] = customer[col]

    # Assign categorical dummy features
    for col in multi_category_columns:
        feature_name = f"{col}_{customer[col]}"

        if feature_name in encoded.columns:
            encoded[feature_name] = 1

    # Apply the original fitted scaler
    encoded[numerical_columns] = scaler.transform(
        encoded[numerical_columns]
    )

    # Preserve exact training feature order
    return encoded[feature_columns]



def build_recommendations(customer: dict, churn_probability: float) -> list[str]:
    recommendations = []

    if customer["Contract"] == "Month-to-month":
        recommendations.append(
            "Consider a tailored annual-plan offer or loyalty benefit. "
            "Make the value clear and avoid forcing a contract change."
        )

    if customer["Tenure Months"] <= 12:
        recommendations.append(
            "Prioritize early-life customer support: check onboarding, "
            "service setup, and whether the customer understands the plan."
        )

    if customer["Payment Method"] == "Electronic check":
        recommendations.append(
            "Offer convenient automatic-payment options and help resolve "
            "any payment friction. Do not assume the payment method causes churn."
        )

    if customer["Internet Service"] == "Fiber optic":
        recommendations.append(
            "Review recent service quality, speed expectations, and support "
            "history before making a retention offer."
        )

    if customer["Monthly Charges"] >= 80:
        recommendations.append(
            "Review the customer's plan and usage. Explain available lower-cost "
            "or better-value options where appropriate."
        )

    if customer["Online Security"] == "No" and customer["Internet Service"] != "No":
        recommendations.append(
            "If relevant to the customer's needs, explain available online "
            "security options without presenting an add-on as a guaranteed fix."
        )

    if customer["Tech Support"] == "No" and customer["Internet Service"] != "No":
        recommendations.append(
            "Make support channels easy to access and ask whether unresolved "
            "technical issues are affecting the experience."
        )

    if churn_probability >= 0.60:
        recommendations.insert(
            0,
            "High-priority human follow-up: review the customer's recent "
            "experience and contact them with a personalized retention conversation.",
        )
    elif churn_probability >= 0.30:
        recommendations.insert(
            0,
            "Proactive check-in: contact the customer to understand satisfaction "
            "and address any service or billing concerns.",
        )
    else:
        recommendations.insert(
            0,
            "Continue normal engagement and monitor future changes in customer "
            "usage, tenure, billing, and support experience.",
        )

    return recommendations


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================
if "page_navigation" not in st.session_state:
    st.session_state.page_navigation = "Overview"

with st.sidebar:
    st.markdown(
        """
        <div class="brand" style="border-bottom:1px solid var(--line);padding:18px 2px 14px 2px;margin-top:8px;margin-bottom:14px;">
            <div class="brand-mark">↗</div>
            <div>
                <div class="brand-name">ChurnGuard</div>
                <div class="brand-sub">CUSTOMER INTELLIGENCE</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">WORKSPACE</div>',
        unsafe_allow_html=True,
    )
    CHURN_NAV = {
        "Overview": ":material/dashboard:",
        "Predict Churn": ":material/person_search:",
        "Model Insights": ":material/analytics:",
        "About Project": ":material/info:",
    }
    for item, icon in CHURN_NAV.items():
        is_active = st.session_state.page_navigation == item
        if st.button(
            f"{icon}  {item}",
            key=f"nav_{item}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.page_navigation = item
            st.rerun()

    page = st.session_state.page_navigation

    st.markdown('<div class="eyebrow" style="margin-top:18px;">MODEL STATUS</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sb-info-row">
          <div class="sb-info-icon">●</div>
          <div>
            <div class="sb-info-title">Status</div>
            <div class="sb-info-val" style="color:var(--teal) !important;">MODEL LOADED</div>
          </div>
        </div>
        <div class="sb-info-row">
          <div class="sb-info-icon">⚙</div>
          <div>
            <div class="sb-info-title">Algorithm</div>
            <div class="sb-info-val">Tuned Logistic Regression</div>
          </div>
        </div>
        <div class="sb-info-row">
          <div class="sb-info-icon">▤</div>
          <div>
            <div class="sb-info-title">Features</div>
            <div class="sb-info-val">{len(feature_columns)} trained input features</div>
          </div>
        </div>
        <div class="sb-note-card">
          Customer churn prediction prototype · Built with Python, Scikit-learn and Streamlit
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# SHARED HEADER
# ============================================================
def page_header(kicker: str, title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="eyebrow">{kicker}</div>
        <h1 style="margin:0 0 8px 0;">{title}</h1>
        <p style="color:#91a4bb; margin-top:0; max-width:850px; line-height:1.6;">
            {subtitle}
        </p>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, foot: str):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-foot">{foot}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE: OVERVIEW
# ============================================================
if page == "Overview":
    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">PREDICTIVE CUSTOMER ANALYTICS</div>
            <h1>See churn before<br>it happens.</h1>
            <p>
                Turn customer information into an early-warning signal.
                Explore churn risk, understand the model, and support
                more informed customer-retention decisions.
            </p>
            <div class="hero-tag"><span class="dot"></span> Tuned Logistic Regression · Ready for prediction</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Model performance")
    st.caption(
        "Holdout evaluation results recorded in the project notebook. "
        "These are model evaluation metrics, not live business KPIs."
    )

    cols = st.columns(5)
    cards = [
        ("Accuracy", "80.53%", "Correct classifications"),
        ("Precision", "64.37%", "Predicted churners that churned"),
        ("Recall", "59.89%", "Actual churners identified"),
        ("F1-score", "62.05%", "Precision-recall balance"),
        ("ROC-AUC", "0.8427", "Class separation"),
    ]
    for col, (label, value, foot) in zip(cols, cards):
        with col:
            metric_card(label, value, foot)

    st.markdown("")
    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        st.markdown(
            """
            <div class="surface">
                <div class="surface-title">The business question</div>
                <div class="surface-caption">
                    Which customers are more likely to discontinue their
                    telecom service, so the business can prioritize
                    thoughtful retention outreach?
                </div>
                <div class="divider"></div>
                <div class="surface-title">What this application does</div>
                <div class="recommendation">01 · Accepts a customer's service, contract, billing and tenure details.</div>
                <div class="recommendation">02 · Applies the same encoding and scaling workflow used during model training.</div>
                <div class="recommendation">03 · Estimates churn probability using the saved Logistic Regression model.</div>
                <div class="recommendation">04 · Provides practical retention ideas for a human team to review.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            """
            <div class="surface">
                <div class="surface-title">Selected model</div>
                <div style="font-family:'Space Grotesk';font-size:1.45rem;font-weight:700;margin:12px 0 5px;">
                    Logistic Regression
                </div>
                <span class="pill">FINAL MODEL</span>
                <div class="divider"></div>
                <div class="surface-caption">
                    Selected in the notebook for its stronger overall
                    performance across accuracy, precision, recall and
                    F1-score. Tuned XGBoost achieved a marginally higher
                    ROC-AUC (0.8468 vs 0.8427).
                </div>
                <div class="divider"></div>
                <div class="small-note">
                    The model's probability is an estimate, not a guarantee.
                    Retention actions should be validated against customer
                    outcomes and business costs.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Start exploring")
    a, b = st.columns(2)
    with a:
        st.button(
            "Run a customer prediction  →",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"page_navigation": "Predict Churn"}),
        )
    with b:
        st.button(
            "Explore model insights  →",
            use_container_width=True,
            on_click=lambda: st.session_state.update({"page_navigation": "Model Insights"}),
        )


# ============================================================
# PAGE: PREDICT CHURN
# ============================================================
elif page == "Predict Churn":
    page_header(
        "CUSTOMER RISK ASSESSMENT",
        "Predict customer churn",
        "Enter a customer's profile below. The app will apply the notebook's "
        "preprocessing workflow and return the model's prediction.",
    )

    st.markdown(
        """
        <div class="surface-caption" style="margin-bottom:16px;">
            <span class="pill">INDIVIDUAL PREDICTION</span>
            &nbsp; Fields are based on the features used by your trained model.
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.form("customer_prediction_form"):
        st.markdown("### 01 · Customer profile")
        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Has Partner", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents", ["No", "Yes"])

        with c2:
            tenure = st.number_input(
                "Tenure (months)", min_value=0, max_value=72, value=12, step=1
            )
            phone_service = st.selectbox("Phone Service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple Lines", ["No", "Yes", "No phone service"]
            )

        with c3:
            paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("### 02 · Internet and additional services")
        s1, s2, s3 = st.columns(3)

        with s1:
            internet_service = st.selectbox(
                "Internet Service", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )

        with s2:
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]
            )

        with s3:
            monthly_charges = st.number_input(
                "Monthly Charges ($)",
                min_value=0.0,
                max_value=200.0,
                value=70.0,
                step=1.0,
                format="%.2f",
            )
            total_charges = st.number_input(
                "Total Charges ($)",
                min_value=0.0,
                max_value=100000.0,
                value=840.0,
                step=10.0,
                format="%.2f",
            )
            st.caption(
                "Use the customer's actual total charges. "
                "It is not automatically calculated from tenure."
            )

        submitted = st.form_submit_button(
            "Analyze churn risk  →", use_container_width=True
        )

    if submitted:
        st.session_state.pop("last_prediction", None)
        customer = {
            "Gender": gender,
            "Senior Citizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "Tenure Months": int(tenure),
            "Phone Service": phone_service,
            "Multiple Lines": multiple_lines,
            "Internet Service": internet_service,
            "Online Security": online_security,
            "Online Backup": online_backup,
            "Device Protection": device_protection,
            "Tech Support": tech_support,
            "Streaming TV": streaming_tv,
            "Streaming Movies": streaming_movies,
            "Contract": contract,
            "Paperless Billing": paperless_billing,
            "Payment Method": payment_method,
            "Monthly Charges": float(monthly_charges),
            "Total Charges": float(total_charges),
        }

        # Keep service combinations consistent with the source dataset.
        if customer["Phone Service"] == "No":
            customer["Multiple Lines"] = "No phone service"

        if customer["Internet Service"] == "No":
            for service_col in [
                "Online Security",
                "Online Backup",
                "Device Protection",
                "Tech Support",
                "Streaming TV",
                "Streaming Movies",
            ]:
                customer[service_col] = "No internet service"

        try:
            input_features = preprocess_customer(customer)
            prediction = int(model.predict(input_features)[0])

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(input_features)[0]
                class_list = list(model.classes_)
                churn_index = class_list.index(1)
                churn_probability = float(probabilities[churn_index])
            else:
                st.error("The selected model does not support probability estimates.")
                st.stop()

            st.session_state["last_prediction"] = {
                "prediction": prediction,
                "probability": churn_probability,
                "customer": customer,
                "input_features": input_features.copy(),
            }
        except Exception as exc:
            st.error("Prediction failed. Check the saved model and preprocessing artifacts.")
            st.exception(exc)

    result = st.session_state.get("last_prediction")

    if result:
        prediction = result["prediction"]
        churn_probability = result["probability"]
        customer = result["customer"]

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("## Prediction result")

        is_churn = prediction == 1
        risk_label = (
            "High" if churn_probability >= 0.60
            else "Medium" if churn_probability >= 0.30
            else "Low"
        )
        result_class = "result-churn" if is_churn else "result-safe"
        result_color = "#ff7185" if is_churn else "#43d9c5"
        outcome = "Likely to churn" if is_churn else "Likely to stay"

        r1, r2 = st.columns([1, 1], gap="large")
        with r1:
            st.markdown(
                f"""
                <div class="result {result_class}">
                    <div class="eyebrow">MODEL PREDICTION</div>
                    <div style="font-family:'Space Grotesk';font-size:1.65rem;font-weight:700;color:{result_color};">
                        {outcome}
                    </div>
                    <div class="probability" style="color:{result_color};">
                        {churn_probability:.1%}
                    </div>
                    <div class="surface-caption">Estimated probability of churn</div>
                    <div class="divider"></div>
                    <span class="pill">{risk_label.upper()} RISK BAND</span>
                    <p class="small-note" style="margin-top:12px;">
                        Risk bands are presentation thresholds for this demo:
                        Low below 30%, Medium 30–59.9%, High 60% or above.
                        They are not separate classes trained by the model.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            st.markdown(
                """
                <div class="surface">
                    <div class="surface-title">Suggested retention actions</div>
                    <div class="surface-caption">
                        Use these as prompts for human review, not automatic decisions.
                    </div>
                """,
                unsafe_allow_html=True,
            )
            for item in build_recommendations(customer, churn_probability):
                st.markdown(
                    f'<div class="recommendation">{item}</div>',
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with st.expander("View the encoded model input"):
            st.dataframe(input_features, use_container_width=True)
            st.caption(
                "This table shows the exact aligned feature row passed to the model "
                "after encoding and scaling."
            )


# ============================================================
# PAGE: MODEL INSIGHTS
# ============================================================
elif page == "Model Insights":
    page_header(
        "MODEL TRANSPARENCY",
        "Understand the model",
        "Review the final model's reported evaluation metrics and inspect "
        "its learned Logistic Regression coefficients.",
    )

    st.markdown("### Holdout performance")
    metrics_data = pd.DataFrame(
        {
            "Metric": ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"],
            "Score": [0.8053, 0.6437, 0.5989, 0.6205, 0.8427],
        }
    )
    st.dataframe(
        metrics_data.style.format({"Score": "{:.2%}"}),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown(
        """
        <div class="surface-caption">
            Accuracy measures overall correct predictions. Precision measures
            how many customers flagged as churners actually churned. Recall
            measures how many actual churners were identified. F1-score balances
            precision and recall. ROC-AUC measures ranking/separation across
            thresholds.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Logistic Regression coefficients")

    coefficients = pd.DataFrame({
        "Feature": feature_columns,
        "Coefficient": model.coef_[0]
    })

    coefficients["Impact"] = np.where(
        coefficients["Coefficient"] > 0,
        "Higher churn odds",
        "Lower churn odds"
    )

    coefficients["Absolute Impact"] = (
        coefficients["Coefficient"].abs()
    )

    coefficients = coefficients.sort_values(
        by="Absolute Impact",
        ascending=False
    )

    st.caption(
        "Positive coefficients increase estimated churn odds, "
        "while negative coefficients decrease them. "
        "These are model associations, not proof of causation."
    )

    st.dataframe(
        coefficients[
            ["Feature", "Coefficient", "Impact"]
        ].style.format({"Coefficient": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Model selection rationale")
    st.markdown(
        """
        Tuned Logistic Regression was selected because it achieved stronger
        results than Tuned XGBoost on accuracy, precision, recall and F1-score
        in the notebook's reported holdout comparison. Tuned XGBoost achieved
        a slightly higher ROC-AUC (0.8468 versus 0.8427).

        The choice reflects the project's reported metric trade-off; it does
        not mean Logistic Regression is universally the best churn model.
        Threshold selection and business costs should be assessed before
        operational use.
        """
    )


# ============================================================
# PAGE: ABOUT PROJECT
# ============================================================
elif page == "About Project":
    page_header(
        "PROJECT DOCUMENTATION",
        "About this project",
        "An end-to-end machine learning project that uses customer account "
        "and service information to estimate the likelihood of telecom churn.",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown(
            """
            <div class="surface">
                <div class="surface-title">Project objective</div>
                <div class="surface-caption">
                    Analyze customer behavior, build and compare classification
                    models, tune model parameters, interpret the selected model,
                    and develop actionable customer-retention recommendations.
                </div>
                <div class="divider"></div>
                <div class="surface-title">Dataset</div>
                <div class="surface-caption">
                    IBM Telco Customer Churn dataset · 7,043 original records.
                    The notebook cleans the data, removes irrelevant columns,
                    handles blank Total Charges values, and builds model features.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="surface">
                <div class="surface-title">Algorithms evaluated</div>
                <div class="recommendation">Logistic Regression</div>
                <div class="recommendation">Decision Tree</div>
                <div class="recommendation">Random Forest</div>
                <div class="recommendation">XGBoost</div>
                <div class="divider"></div>
                <div class="surface-title">Technology stack</div>
                <div class="surface-caption">
                    Python · Pandas · NumPy · Scikit-learn · XGBoost ·
                    Matplotlib / Seaborn · Joblib · Streamlit
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Important limitations")
    st.warning(
        "This is a portfolio demonstration using a model trained on a historical "
        "dataset. The prediction is not a guarantee that a customer will churn. "
        "The application does not connect to a live telecom CRM, and its retention "
        "suggestions are heuristic prompts rather than experimentally validated interventions."
    )
    st.markdown(
        """
        **Responsible use:** Do not use a churn score as the sole basis for
        denying service, changing prices, or treating customers differently.
        Review predictions with context and evaluate retention campaigns using
        real business outcomes.
        """
    )


# ============================================================
# FOOTER
# ============================================================
st.markdown(
    """
    <div style="border-top:1px solid rgba(148,163,184,.16);margin-top:38px;padding-top:16px;
                color:#71869e;font-size:.72rem;display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;">
        <span>CHURNGUARD · CUSTOMER CHURN PREDICTION</span>
        <span>Machine learning decision support · Portfolio prototype</span>
    </div>
    """,
    unsafe_allow_html=True,
)
