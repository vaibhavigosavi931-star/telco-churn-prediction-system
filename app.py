from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

try:
    import plotly.graph_objects as go
    PLOTLY_AVAILABLE = True
    PLOTLY_IMPORT_ERROR = ""
except ImportError as exc:
    PLOTLY_AVAILABLE = False
    PLOTLY_IMPORT_ERROR = str(exc)

try:
    import shap
    SHAP_AVAILABLE = True
    SHAP_IMPORT_ERROR = ""
except ImportError as exc:
    SHAP_AVAILABLE = False
    SHAP_IMPORT_ERROR = str(exc)


BUNDLE_PATH = Path("churn_model_bundle.joblib")

PERSONAS: dict[str, dict[str, Any]] = {
    "Custom Input": {},
    "High-Risk New Fiber Customer": {
        "tenure": 2,
        "monthly_charges": 94.5,
        "total_charges": 189.0,
        "contract": "Month-to-month",
        "internet_service": "Fiber optic",
        "tech_support": "No",
        "online_security": "No",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "senior_citizen": 0,
    },
    "Loyal Two-Year Contract Customer": {
        "tenure": 60,
        "monthly_charges": 64.0,
        "total_charges": 3840.0,
        "contract": "Two year",
        "internet_service": "DSL",
        "tech_support": "Yes",
        "online_security": "Yes",
        "payment_method": "Credit card (automatic)",
        "paperless_billing": "No",
        "senior_citizen": 0,
    },
}


def inject_custom_css() -> None:
    """Apply soft sage green and warm neutral executive theme styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #FFFFFF;
            color: #2F3E46;
        }
        [data-testid="stSidebar"] {
            background-color: #F6F8F7;
            border-right: 1px solid #DFE6E2;
        }
        .dashboard-header {
            background: linear-gradient(135deg, #E4EFE9 0%, #F6F8F7 100%);
            border: 1px solid #DFE6E2;
            border-radius: 12px;
            padding: 1.25rem 1.5rem;
            margin-bottom: 1.25rem;
        }
        .dashboard-title {
            color: #2F3E46;
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            letter-spacing: -0.02em;
        }
        .dashboard-subtitle {
            color: #4A5D66;
            font-size: 0.98rem;
            margin: 0;
        }
        .kpi-card {
            background-color: #F6F8F7;
            border: 1px solid #DFE6E2;
            border-radius: 10px;
            padding: 1rem 1.15rem;
            height: 100%;
        }
        .kpi-label {
            color: #526770;
            font-size: 0.80rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }
        .kpi-value {
            color: #2F3E46;
            font-size: 1.55rem;
            font-weight: 700;
            line-height: 1.2;
        }
        .kpi-sub {
            color: #5E737D;
            font-size: 0.82rem;
            margin-top: 0.3rem;
        }
        .badge-low {
            display: inline-block;
            background-color: #E4EFE9;
            color: #2D5A4B;
            border: 1px solid #BBD6C8;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .badge-moderate {
            display: inline-block;
            background-color: #FDF3E1;
            color: #9A6315;
            border: 1px solid #F1D39D;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .badge-high {
            display: inline-block;
            background-color: #FCE9E7;
            color: #A23B35;
            border: 1px solid #EABAB5;
            padding: 0.15rem 0.6rem;
            border-radius: 999px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .section-card {
            background-color: #F6F8F7;
            border: 1px solid #DFE6E2;
            border-radius: 10px;
            padding: 1rem 1.2rem;
            margin-top: 0.5rem;
        }
        .action-item {
            background-color: #FFFFFF;
            border-left: 4px solid #3B6E5C;
            border-top: 1px solid #DFE6E2;
            border-right: 1px solid #DFE6E2;
            border-bottom: 1px solid #DFE6E2;
            border-radius: 6px;
            padding: 0.65rem 0.85rem;
            margin-bottom: 0.55rem;
        }
        .action-title {
            color: #2F3E46;
            font-weight: 600;
            font-size: 0.92rem;
        }
        .action-desc {
            color: #526770;
            font-size: 0.84rem;
            margin-top: 0.15rem;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #F6F8F7;
            border: 1px solid #DFE6E2;
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1.1rem;
            color: #2F3E46;
        }
        .stTabs [aria-selected="true"] {
            background-color: #E4EFE9 !important;
            border-color: #3B6E5C !important;
            color: #2D5A4B !important;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_bundle(path: str) -> tuple[Any, Any]:
    """Load and cache the fitted preprocessor and classifier from disk."""
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "preprocessor" not in bundle or "model" not in bundle:
        raise KeyError("Model bundle must be a dictionary with 'preprocessor' and 'model' keys.")
    return bundle["preprocessor"], bundle["model"]


@st.cache_resource
def load_shap_explainer(_model: Any) -> Any:
    """Create and cache a SHAP TreeExplainer for the fitted gradient-boosted model."""
    return shap.TreeExplainer(_model)


def extract_preprocessor_defaults(preprocessor: Any) -> tuple[dict[str, Any], set[str], set[str]]:
    """Extract valid default values (medians/modes) and column types from fitted transformers."""
    defaults: dict[str, Any] = {}
    num_cols: set[str] = set()
    cat_cols: set[str] = set()

    for name, transformer, cols in getattr(preprocessor, "transformers_", []):
        if transformer == "drop" or cols is None:
            continue
        col_list = list(cols)
        stats = None
        if hasattr(transformer, "named_steps") and "imputer" in transformer.named_steps:
            stats = getattr(transformer.named_steps["imputer"], "statistics_", None)

        if name == "num":
            num_cols.update(col_list)
            for idx, col in enumerate(col_list):
                val = stats[idx] if stats is not None and idx < len(stats) else 0.0
                defaults[col] = float(val) if pd.notna(val) else 0.0
        else:
            cat_cols.update(col_list)
            for idx, col in enumerate(col_list):
                val = stats[idx] if stats is not None and idx < len(stats) else "No"
                defaults[col] = str(val) if pd.notna(val) else "No"

    return defaults, num_cols, cat_cols


def derive_engineered_fields(row: dict[str, Any]) -> dict[str, Any]:
    """Compute engineered Telco features consistently with the cleaned training schema."""
    tenure = float(row.get("tenure", 0) or 0)
    monthly = float(row.get("MonthlyCharges", 0) or 0)
    contract = str(row.get("Contract", "Month-to-month"))
    internet = str(row.get("InternetService", "Fiber optic"))
    payment_method = str(row.get("PaymentMethod", "Electronic check"))

    if tenure <= 12:
        tenure_cohort = "0-12 Months"
    elif tenure <= 24:
        tenure_cohort = "13-24 Months"
    elif tenure <= 48:
        tenure_cohort = "25-48 Months"
    else:
        tenure_cohort = "49+ Months"

    if monthly < 35:
        charge_tier = "Low (<)"
    elif monthly < 70:
        charge_tier = "Medium (-.99)"
    elif monthly < 95:
        charge_tier = "High (-.99)"
    else:
        charge_tier = "Premium (+)"

    payment_type = "Automatic" if "automatic" in payment_method.lower() else "Manual"

    addon_cols = [
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    addon_count = sum(1 for col in addon_cols if str(row.get(col, "No")) == "Yes")

    # Heuristic pre-outcome risk score aligned to the 0-100 scale in the dataset
    score = 0
    if contract == "Month-to-month":
        score += 35
    elif contract == "One year":
        score += 15

    if tenure <= 12:
        score += 25
    elif tenure <= 24:
        score += 15
    elif tenure <= 48:
        score += 5

    if internet == "Fiber optic":
        score += 15
    elif internet == "DSL":
        score += 5

    if payment_method == "Electronic check":
        score += 15
    elif payment_method == "Mailed check":
        score += 5

    if internet != "No":
        if str(row.get("OnlineSecurity", "No")) == "No":
            score += 5
        if str(row.get("TechSupport", "No")) == "No":
            score += 5

    risk_score = int(min(max(score, 0), 100))
    if risk_score >= 70:
        risk_tier = "High Risk"
    elif risk_score >= 40:
        risk_tier = "Medium Risk"
    else:
        risk_tier = "Low Risk"

    return {
        "TenureCohort": tenure_cohort,
        "ChargeTier": charge_tier,
        "PaymentType": payment_type,
        "AddonServiceCount": addon_count,
        "RiskScore": risk_score,
        "RiskTier": risk_tier,
    }


def align_dataframe_for_preprocessor(
    df_in: pd.DataFrame,
    preprocessor: Any,
    defaults: dict[str, Any],
    num_cols: set[str],
    cat_cols: set[str],
) -> pd.DataFrame:
    """Align raw or partial customer records to the exact schema and dtypes expected by preprocessor."""
    work = df_in.copy()

    # Fill engineered features row-wise only if missing from uploaded/input DataFrame
    engineered_keys = {"TenureCohort", "ChargeTier", "PaymentType", "AddonServiceCount", "RiskScore", "RiskTier"}
    expected_cols = list(getattr(preprocessor, "feature_names_in_", work.columns))
    missing_engineered = [k for k in engineered_keys if k in expected_cols and k not in work.columns]
    if missing_engineered:
        derived_df = pd.DataFrame([derive_engineered_fields(rec) for rec in work.to_dict(orient="records")])
        for col in missing_engineered:
            work[col] = derived_df[col].values

    for col in expected_cols:
        if col not in work.columns:
            work[col] = defaults.get(col, 0.0 if col in num_cols else "No")

    work = work[expected_cols].copy()

    for col in expected_cols:
        if col in num_cols:
            work[col] = pd.to_numeric(work[col], errors="coerce").fillna(defaults.get(col, 0.0)).astype(float)
        elif col in cat_cols:
            # Cast pandas string/categorical columns safely to object strings for sklearn encoders
            work[col] = work[col].fillna(defaults.get(col, "No")).astype(str).astype(object)

    return work


def normalize_shap_values(raw_shap: Any) -> np.ndarray:
    """Normalize binary classifier SHAP output (Explanation, list, 3D, or 2D) to (n_samples, n_features)."""
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values

    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[1] if len(raw_shap) > 1 else raw_shap[0])
    else:
        arr = np.asarray(raw_shap)
        if arr.ndim == 3:
            arr = arr[:, :, 1] if arr.shape[2] > 1 else arr[:, :, 0]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)

    if arr.ndim != 2:
        raise ValueError(f"Unsupported SHAP output shape: {arr.shape}")
    return arr


def format_feature_name(raw_name: str) -> str:
    """Convert ColumnTransformer feature names into readable executive labels."""
    clean = raw_name
    for prefix in ("num__", "cat__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
            break
    if "_" in clean:
        col, val = clean.split("_", 1)
        return f"{col}: {val}"
    return clean


def classify_risk_segment(churn_prob: float) -> tuple[str, str]:
    """Return risk segment label and CSS badge class."""
    if churn_prob >= 0.65:
        return "High Risk", "badge-high"
    if churn_prob >= 0.35:
        return "Moderate Risk", "badge-moderate"
    return "Low Risk", "badge-low"


def build_gauge_figure(churn_prob: float, threshold: float) -> Any:
    """Create a Plotly semi-circular gauge chart with sage/amber/coral zones and threshold marker."""
    prob_pct = churn_prob * 100.0
    thresh_pct = threshold * 100.0

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            number={"suffix": "%", "valueformat": ".1f", "font": {"size": 40, "color": "#2F3E46"}},
            title={"text": "Churn Probability vs. Decision Threshold", "font": {"size": 15, "color": "#2F3E46"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#526770", "ticksuffix": "%"},
                "bar": {"color": "#3B6E5C", "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#DFE6E2",
                "steps": [
                    {"range": [0, 35], "color": "#E4EFE9"},
                    {"range": [35, 65], "color": "#FDF3E1"},
                    {"range": [65, 100], "color": "#FCE9E7"},
                ],
                "threshold": {
                    "line": {"color": "#2F3E46", "width": 4},
                    "thickness": 0.85,
                    "value": thresh_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=300,
        margin=dict(l=25, r=25, t=55, b=15),
        paper_bgcolor="#F6F8F7",
        font={"family": "sans-serif", "color": "#2F3E46"},
    )
    return fig


def build_shap_bar_figure(feature_names: np.ndarray, shap_row: np.ndarray, top_n: int = 10) -> Any:
    """Build a horizontal Plotly bar chart of the top local SHAP churn drivers."""
    df_shap = pd.DataFrame(
        {
            "Feature": [format_feature_name(f) for f in feature_names],
            "SHAP Impact": shap_row,
            "Abs Impact": np.abs(shap_row),
        }
    ).sort_values("Abs Impact", ascending=False).head(top_n)

    # Reverse order so highest impact sits at the top of the horizontal bar chart
    df_shap = df_shap.iloc[::-1].copy()
    colors = ["#C85A53" if val > 0 else "#3B6E5C" for val in df_shap["SHAP Impact"]]
    directions = ["Increases Churn Risk" if val > 0 else "Reduces Churn Risk" for val in df_shap["SHAP Impact"]]

    fig = go.Figure(
        go.Bar(
            x=df_shap["SHAP Impact"],
            y=df_shap["Feature"],
            orientation="h",
            marker_color=colors,
            customdata=directions,
            hovertemplate="<b>%{y}</b><br>SHAP log-odds impact: %{x:+.4f}<br>%{customdata}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.5, line_color="#2F3E46")
    fig.update_layout(
        title=dict(
            text="Top 10 Local SHAP Drivers (Coral = Risk Up, Sage = Risk Down)",
            font=dict(size=15, color="#2F3E46"),
        ),
        xaxis_title="SHAP Value (Impact on Churn Log-Odds)",
        yaxis_title="",
        height=440,
        margin=dict(l=10, r=20, t=50, b=40),
        paper_bgcolor="#F6F8F7",
        plot_bgcolor="#FFFFFF",
        xaxis=dict(gridcolor="#E8EEEC", zeroline=False),
        yaxis=dict(tickfont=dict(size=12, color="#2F3E46")),
    )
    return fig


def generate_retention_actions(profile: dict[str, Any], churn_prob: float) -> list[tuple[str, str]]:
    """Generate dynamic retention recommendations tailored to customer attributes and risk."""
    actions: list[tuple[str, str]] = []

    if profile["Contract"] == "Month-to-month":
        actions.append(
            (
                "Offer Annual Contract Migration Incentive",
                "Customer is on a flexible Month-to-month plan. Present a 10–15% loyalty discount or bill credit to lock in a 1-year or 2-year agreement.",
            )
        )

    if profile["tenure"] <= 12:
        actions.append(
            (
                "Launch 90-Day Early-Tenure Onboarding Check-In",
                f"Short tenure ({int(profile['tenure'])} months) is a primary churn window. Schedule proactive service health outreach and billing walkthrough.",
            )
        )

    if profile["PaymentMethod"] == "Electronic check":
        actions.append(
            (
                "Convert Electronic Check to Auto-Pay",
                "Electronic check payers exhibit elevated churn. Offer a one-time $10–$15 statement credit to enroll in automatic bank or card payments.",
            )
        )

    if profile["InternetService"] == "Fiber optic" and (
        profile["TechSupport"] == "No" or profile["OnlineSecurity"] == "No"
    ):
        actions.append(
            (
                "Bundle Tech Support & Online Security Trial",
                "Fiber optic customer lacks Tech Support and/or Online Security. Provide a complimentary 3-month protection & priority support add-on.",
            )
        )

    if profile["MonthlyCharges"] >= 80:
        actions.append(
            (
                "Right-Size Plan & Value Review",
                f"High monthly spend (${profile['MonthlyCharges']:.2f}/mo). Review usage and offer a tailored tier bundle to improve perceived value.",
            )
        )

    if not actions:
        if churn_prob < 0.35:
            actions.append(
                (
                    "Maintain Loyalty & Referral Engagement",
                    "Account shows strong retention signals. Enroll customer in VIP referral rewards or cross-sell low-friction add-ons at renewal.",
                )
            )
        else:
            actions.append(
                (
                    "Proactive Retention Specialist Outreach",
                    "Moderate/elevated risk driven by combined profile factors. Trigger an account review call before the next billing cycle.",
                )
            )

    return actions


def init_sidebar_state() -> None:
    """Initialize sidebar session_state defaults once."""
    defaults = {
        "persona": "Custom Input",
        "tenure": 12,
        "monthly_charges": 75.0,
        "total_charges": 900.0,
        "contract": "Month-to-month",
        "internet_service": "Fiber optic",
        "tech_support": "No",
        "online_security": "No",
        "payment_method": "Electronic check",
        "paperless_billing": "Yes",
        "senior_citizen": 0,
        "threshold": 0.50,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def on_persona_change() -> None:
    """Populate realistic customer defaults when a preset persona is selected."""
    selected = st.session_state.get("persona", "Custom Input")
    preset = PERSONAS.get(selected, {})
    for key, val in preset.items():
        st.session_state[key] = val


def on_charge_driver_change() -> None:
    """Auto-calculate TotalCharges when tenure or MonthlyCharges changes."""
    st.session_state["total_charges"] = float(
        round(st.session_state["tenure"] * st.session_state["monthly_charges"], 2)
    )


def render_kpi_card(label: str, value_html: str, subtext: str) -> None:
    """Render a warm neutral KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value_html}</div>
            <div class="kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Telco Customer Retention & Churn Intelligence",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="dashboard-header">
            <h1 class="dashboard-title">Telco Customer Retention & Churn Intelligence</h1>
            <p class="dashboard-subtitle">
                Real-time customer churn risk scoring, local SHAP driver explainability, and targeted retention playbooks.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not BUNDLE_PATH.exists():
        st.error(
            f"Model bundle `{BUNDLE_PATH}` was not found in the workspace. "
            "Run the model export cell in `01_data_setup.ipynb` first."
        )
        st.stop()

    try:
        preprocessor, model = load_bundle(str(BUNDLE_PATH))
    except Exception as exc:
        st.error(f"Failed to load `{BUNDLE_PATH}`: {exc}")
        st.stop()

    defaults, num_cols, cat_cols = extract_preprocessor_defaults(preprocessor)
    init_sidebar_state()

    # Sidebar: Customer Profile & Controls
    with st.sidebar:
        st.header("Customer Profile & Controls")
        st.selectbox(
            "Quick Load Persona",
            list(PERSONAS.keys()),
            key="persona",
            on_change=on_persona_change,
            help="Auto-populate realistic customer profiles to compare churn risk.",
        )

        st.divider()
        st.subheader("Tenure & Billing")
        st.slider(
            "Tenure (Months)",
            min_value=0,
            max_value=72,
            step=1,
            key="tenure",
            on_change=on_charge_driver_change,
        )
        st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            step=1.0,
            key="monthly_charges",
            on_change=on_charge_driver_change,
        )
        st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            step=10.0,
            key="total_charges",
            help="Auto-calculated as Tenure × Monthly Charges; edit directly to override.",
        )

        st.subheader("Contract & Services")
        st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"],
            key="contract",
        )
        st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"],
            key="internet_service",
        )

        if st.session_state["internet_service"] == "No":
            st.session_state["tech_support"] = "No internet service"
            st.session_state["online_security"] = "No internet service"
            tech_options = ["No internet service"]
            sec_options = ["No internet service"]
        else:
            if st.session_state["tech_support"] == "No internet service":
                st.session_state["tech_support"] = "No"
            if st.session_state["online_security"] == "No internet service":
                st.session_state["online_security"] = "No"
            tech_options = ["No", "Yes"]
            sec_options = ["No", "Yes"]

        st.selectbox("Tech Support", tech_options, key="tech_support")
        st.selectbox("Online Security", sec_options, key="online_security")

        st.subheader("Payment & Account")
        st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            key="payment_method",
        )
        st.selectbox("Paperless Billing", ["Yes", "No"], key="paperless_billing")
        st.selectbox(
            "Senior Citizen",
            [0, 1],
            key="senior_citizen",
            format_func=lambda x: "Yes (1)" if x == 1 else "No (0)",
        )

        st.divider()
        threshold = st.slider(
            "Classification Threshold",
            min_value=0.10,
            max_value=0.90,
            step=0.01,
            key="threshold",
            help="Probability cutoff used to classify accounts as Likely to Churn vs. Likely to Retain.",
        )

    # Build real-time single-customer feature record
    customer_row = dict(defaults)
    customer_row.update(
        {
            "tenure": int(st.session_state["tenure"]),
            "MonthlyCharges": float(st.session_state["monthly_charges"]),
            "TotalCharges": float(st.session_state["total_charges"]),
            "Contract": st.session_state["contract"],
            "InternetService": st.session_state["internet_service"],
            "TechSupport": st.session_state["tech_support"],
            "OnlineSecurity": st.session_state["online_security"],
            "PaymentMethod": st.session_state["payment_method"],
            "PaperlessBilling": st.session_state["paperless_billing"],
            "SeniorCitizen": int(st.session_state["senior_citizen"]),
        }
    )
    if customer_row["InternetService"] == "No":
        for addon in ("OnlineBackup", "DeviceProtection", "StreamingTV", "StreamingMovies"):
            if addon in customer_row:
                customer_row[addon] = "No internet service"
    customer_row.update(derive_engineered_fields(customer_row))

    tab1, tab2 = st.tabs(["Single Customer Simulator", "Batch CSV Scoring"])

    # Tab 1: Real-time Single Customer Simulator
    with tab1:
        try:
            single_df = align_dataframe_for_preprocessor(
                pd.DataFrame([customer_row]),
                preprocessor,
                defaults,
                num_cols,
                cat_cols,
            )
            X_single_proc = preprocessor.transform(single_df)
            churn_prob = float(model.predict_proba(X_single_proc)[0, 1])
        except Exception as exc:
            st.error(f"Unable to score customer profile: {exc}")
            st.stop()

        predicted_churn = churn_prob >= threshold
        outcome_label = "Likely to Churn" if predicted_churn else "Likely to Retain"
        outcome_badge = "badge-high" if predicted_churn else "badge-low"
        risk_segment, risk_badge = classify_risk_segment(churn_prob)
        revenue_at_risk = churn_prob * customer_row["MonthlyCharges"] * 12.0

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(
                "Churn Probability",
                f"{churn_prob * 100:.1f}%",
                f"Decision threshold: {threshold * 100:.0f}%",
            )
        with k2:
            render_kpi_card(
                "Predicted Outcome",
                f"<span class='{outcome_badge}'>{outcome_label}</span>",
                "Based on active threshold",
            )
        with k3:
            render_kpi_card(
                "Risk Segment",
                f"<span class='{risk_badge}'>{risk_segment}</span>",
                "Low <35% | Mod 35–65% | High ≥65%",
            )
        with k4:
            render_kpi_card(
                "12-Month Revenue at Risk",
                f"${revenue_at_risk:,.2f}",
                f"Annualized at ${customer_row['MonthlyCharges']:.2f}/mo",
            )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        left_col, right_col = st.columns([1.0, 1.25], gap="large")

        with left_col:
            if PLOTLY_AVAILABLE:
                st.plotly_chart(
                    build_gauge_figure(churn_prob, threshold),
                    width="stretch",
                )
            else:
                st.warning(f"Plotly is unavailable ({PLOTLY_IMPORT_ERROR}). Showing progress indicator instead.")
                st.progress(min(max(churn_prob, 0.0), 1.0))

            st.markdown("<div class='section-card'>", unsafe_allow_html=True)
            st.subheader("Recommended Retention Actions")
            for title, desc in generate_retention_actions(customer_row, churn_prob):
                st.markdown(
                    f"""
                    <div class="action-item">
                        <div class="action-title">{title}</div>
                        <div class="action-desc">{desc}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with right_col:
            if not SHAP_AVAILABLE:
                st.warning(
                    f"SHAP is not installed ({SHAP_IMPORT_ERROR}). "
                    "Install `shap` (`python -m pip install shap`) to view local feature drivers."
                )
            elif not PLOTLY_AVAILABLE:
                st.warning(
                    f"Plotly is not installed ({PLOTLY_IMPORT_ERROR}). "
                    "Install `plotly` (`python -m pip install plotly`) to render the SHAP driver chart."
                )
            else:
                try:
                    explainer = load_shap_explainer(model)
                    raw_shap = explainer.shap_values(X_single_proc)
                    shap_matrix = normalize_shap_values(raw_shap)
                    feature_names = preprocessor.get_feature_names_out()
                    st.plotly_chart(
                        build_shap_bar_figure(feature_names, shap_matrix[0], top_n=10),
                        width="stretch",
                    )
                except Exception as exc:
                    st.error(f"Could not compute SHAP explanations: {exc}")

    # Tab 2: Batch CSV Scoring
    with tab2:
        st.markdown(
            "Upload a raw or cleaned Telco customer CSV file to score accounts in bulk "
            "using the active classification threshold."
        )
        uploaded_file = st.file_uploader("Upload Customer CSV", type=["csv"])

        if uploaded_file is None:
            st.info(
                "Upload a `.csv` file above to generate batch churn probabilities, "
                "prioritize high-risk accounts, and download scored results."
            )
        else:
            try:
                batch_raw = pd.read_csv(uploaded_file)
                if batch_raw.empty:
                    st.warning("Uploaded CSV file contains no rows.")
                    st.stop()

                batch_aligned = align_dataframe_for_preprocessor(
                    batch_raw,
                    preprocessor,
                    defaults,
                    num_cols,
                    cat_cols,
                )
                X_batch_proc = preprocessor.transform(batch_aligned)
                batch_probs = model.predict_proba(X_batch_proc)[:, 1]

                scored_df = batch_raw.copy()
                scored_df["Churn_Probability"] = np.round(batch_probs, 4)
                scored_df["Churn_Probability_Pct"] = np.round(batch_probs * 100.0, 2)
                scored_df["Predicted_Outcome"] = np.where(
                    batch_probs >= threshold, "Likely to Churn", "Likely to Retain"
                )
                scored_df["Risk_Segment"] = [classify_risk_segment(p)[0] for p in batch_probs]

                if "MonthlyCharges" in scored_df.columns:
                    mc = pd.to_numeric(scored_df["MonthlyCharges"], errors="coerce").fillna(0.0)
                    scored_df["Revenue_At_Risk_12M"] = np.round(batch_probs * mc * 12.0, 2)

                scored_sorted = scored_df.sort_values("Churn_Probability", ascending=False).reset_index(drop=True)

                total_customers = len(scored_sorted)
                high_risk_count = int((batch_probs >= 0.65).sum())
                avg_prob_pct = float(np.mean(batch_probs) * 100.0)

                b1, b2, b3 = st.columns(3)
                with b1:
                    render_kpi_card("Customers Scored", f"{total_customers:,}", "Total rows processed")
                with b2:
                    render_kpi_card(
                        "High-Risk Count",
                        f"{high_risk_count:,}",
                        f"{(high_risk_count / total_customers) * 100:.1f}% with probability ≥ 65%",
                    )
                with b3:
                    render_kpi_card(
                        "Average Churn Probability",
                        f"{avg_prob_pct:.1f}%",
                        f"Active threshold: {threshold * 100:.0f}%",
                    )

                st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
                st.subheader("Highest-Risk Accounts Preview")
                st.dataframe(scored_sorted, width="stretch", height=420)

                csv_bytes = scored_sorted.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="Download Scored CSV",
                    data=csv_bytes,
                    file_name="telco_churn_scored.csv",
                    mime="text/csv",
                    type="primary",
                )
            except Exception as exc:
                st.error(f"Batch scoring failed: {exc}")


if __name__ == "__main__":
    main()
