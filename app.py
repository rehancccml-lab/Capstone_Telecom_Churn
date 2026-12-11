import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import streamlit.components.v1 as components

# =============================================
# PAGE CONFIGURATION
# =============================================

st.set_page_config(
    page_title="Telecom Churn Intelligence",
    page_icon="📡",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent


# =============================================
# CUSTOM UI AND CSS
# =============================================

st.markdown("""
<style>

/* Main background */

.stApp {
    background: radial-gradient(
        ellipse at top,
        #101e35 0%,
        #050910 60%,
        #020408 100%
    );
    color: #ffffff;
    box-shadow: inset 0 0 45px #075985;
    min-height: 100vh;
}

/* Hide default header and footer */

header[data-testid="stHeader"] {
    background: transparent;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

/* Page spacing */

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* Main heading */

.main-title {
    text-align: center;
    font-size: clamp(28px, 4vw, 46px);
    font-weight: 800;
    letter-spacing: 2px;
    color: #38bdf8;
    text-shadow:
        0 0 10px #0284c7,
        0 0 25px #0369a1;
    margin-bottom: 10px;
}

/* Subtitle */

.subtitle {
    text-align: center;
    font-size: 17px;
    color: #94a3b8;
    letter-spacing: 2px;
    margin-bottom: 35px;
}

/* Section headings */

h1, h2, h3 {
    color: #38bdf8 !important;
}

p, label {
    color: #e2e8f0 !important;
}

/* Input labels */

[data-testid="stWidgetLabel"] p {
    color: #e2e8f0 !important;
    font-weight: 600;
}

/* Dropdown fields */

[data-baseweb="select"] > div {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
    color: white;
}

/* Dropdown menu */

[data-baseweb="popover"] {
    background-color: #0f172a;
}

[data-baseweb="menu"] {
    background-color: #0f172a;
    color: white;
}

/* Numerical inputs */

[data-testid="stNumberInput"] input {
    background-color: #0f172a;
    color: white;
}

/* Input borders */

[data-baseweb="input"] {
    background-color: #0f172a;
    border: 1px solid #334155;
    border-radius: 10px;
}

/* Containers */

[data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid #164e63;
    border-radius: 16px;
    box-shadow: 0 0 15px rgba(14, 165, 233, 0.12);
}

/* Tabs */

.stTabs [data-baseweb="tab-list"] {
    gap: 12px;
    background-color: #080e1c;
    padding: 10px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    background-color: #111c30;
    color: #cbd5e1;
    padding: 12px 24px;
    border-radius: 8px;
    height: 50px;
}

.stTabs [aria-selected="true"] {
    background-color: #075985 !important;
    color: white !important;
    box-shadow: 0 0 15px #0284c7;
}

/* Prediction button */

.stButton > button {
    width: 100%;
    background: linear-gradient(
        90deg, #0369a1, #0284c7
    );
    color: white;
    border: 1px solid #38bdf8;
    border-radius: 12px;
    font-size: 18px;
    font-weight: bold;
    min-height: 50px;
    box-shadow: 0 0 15px rgba(56, 189, 248, 0.4);
}

.stButton > button:hover {
    background: #0ea5e9;
    box-shadow: 0 0 25px #0284c7;
    color: white;
}

/* Metric cards */

[data-testid="stMetric"] {
    background: #111c30;
    border: 1px solid #164e63;
    border-radius: 15px;
    padding: 20px;
    box-shadow: 0 0 12px rgba(14, 165, 233, 0.12);
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
}

[data-testid="stMetricLabel"] {
    color: #e2e8f0 !important;
}

/* Prediction result card */

.result-card {
    background: linear-gradient(
        145deg, #111c30, #080e1c
    );
    border: 1px solid #164e63;
    border-radius: 20px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 0 25px rgba(14, 165, 233, 0.2);
    margin-bottom: 20px;
}

/* Retention recommendation card */

.recommendation-card {
    background-color: #111c30;
    border-left: 4px solid #38bdf8;
    border-radius: 8px;
    padding: 18px;
    margin: 10px 0;
    color: #e2e8f0;
}

/* Footer */

.custom-footer {
    text-align: center;
    color: #64748b;
    font-size: 14px;
    margin-top: 60px;
    padding: 20px;
    border-top: 1px solid #1e293b;
}

</style>
""", unsafe_allow_html=True)


# =============================================
# LOAD TRAINED MODEL
# =============================================

@st.cache_resource
def load_model():
    return joblib.load(ROOT / "churn_model.pkl")


try:
    model = load_model()

except Exception as error:
    st.error(f"Unable to load model: {error}")
    st.stop()


# =============================================
# MAIN HEADING
# =============================================

st.markdown("""
<div class="main-title">
    📡 TELECOM CHURN INTELLIGENCE
</div>

<div class="subtitle">
    PREDICTIVE ANALYTICS & CUSTOMER RETENTION SYSTEM
</div>
""", unsafe_allow_html=True)


# =============================================
# FEATURE NAMES
# =============================================

features = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]


# =============================================
# RETENTION RECOMMENDATIONS
# =============================================

def get_recommendations(customer, prediction):

    recommendations = []

    if prediction == 0:

        return [
            "Maintain regular customer engagement.",
            "Continue monitoring customer satisfaction."
        ]

    if customer["Contract"] == "Month-to-month":

        recommendations.append(
            "Offer a discounted long-term subscription."
        )

    if customer["tenure"] < 12:

        recommendations.append(
            "Provide personalized onboarding support."
        )

    if customer["MonthlyCharges"] >= 80:

        recommendations.append(
            "Review monthly charges and offer affordable plans."
        )

    if customer["TechSupport"] == "No":

        recommendations.append(
            "Offer complimentary technical support."
        )

    if customer["PaymentMethod"] == "Electronic check":

        recommendations.append(
            "Offer convenient automatic payment options."
        )

    if not recommendations:

        recommendations.append(
            "Contact the customer to understand service concerns."
        )

    return recommendations


# =============================================
# CHURN SCORE GAUGE
# =============================================
def show_gauge(probability, prediction):

    score = probability * 100

    if prediction == 1:
        color = "#ff4757"
        status = "PREDICTED TO CHURN"

    else:
        color = "#22c55e"
        status = "PREDICTED TO STAY"

    components.html(f"""
    <html>
    <body style="margin:0; background:transparent;">

        <div style="
            background: linear-gradient(145deg, #111c30, #080e1c);
            border: 1px solid #164e63;
            border-radius: 20px;
            padding: 25px;
            text-align: center;
            font-family: Arial, sans-serif;
            box-shadow: 0 0 15px rgba(14,165,233,0.2);
        ">

            <h2 style="color:{color};">
                {status}
            </h2>

            <svg viewBox="0 0 300 180"
                 width="100%"
                 style="max-width:350px;">

                <path
                    d="M 25 150 A 125 125 0 0 1 275 150"
                    fill="none"
                    stroke="#263449"
                    stroke-width="22"
                    stroke-linecap="round"
                />

                <path
                    d="M 25 150 A 125 125 0 0 1 275 150"
                    fill="none"
                    stroke="{color}"
                    stroke-width="22"
                    stroke-linecap="round"
                    pathLength="100"
                    stroke-dasharray="{score} 100"
                />

                <text
                    x="150"
                    y="120"
                    text-anchor="middle"
                    fill="{color}"
                    font-size="42"
                    font-weight="bold">
                    {score:.1f}%
                </text>

                <text
                    x="150"
                    y="145"
                    text-anchor="middle"
                    fill="#94a3b8"
                    font-size="12">
                    CUSTOMER CHURN SCORE
                </text>

            </svg>

        </div>

    </body>
    </html>
    """, height=350)
     



# =============================================
# APPLICATION TABS
# =============================================

tab1, tab2, tab3, tab4 = st.tabs([

    "🎯 Prediction",

    "📊 Customer Analytics",

    "🧠 SHAP Analysis",

    "📁 Bulk Prediction"

])


# =============================================
# TAB 1 - INDIVIDUAL PREDICTION
# =============================================

with tab1:

    left, right = st.columns(
        [1.3, 1],
        gap="large"
    )

    with left:

        st.subheader("Customer Information")

        with st.container(border=True):

            col1, col2 = st.columns(2)

            with col1:

                gender = st.selectbox(
                    "Gender",
                    ["Male", "Female"]
                )

                senior = st.selectbox(
                    "Senior Citizen",
                    ["No", "Yes"]
                )

                partner = st.selectbox(
                    "Partner",
                    ["No", "Yes"]
                )

                dependents = st.selectbox(
                    "Dependents",
                    ["No", "Yes"]
                )

                tenure = st.number_input(
                    "Tenure (Months)",
                    min_value=0,
                    value=12,
                    step=1
                )

            with col2:

                contract = st.selectbox(
                    "Contract Type",
                    [
                        "Month-to-month",
                        "One year",
                        "Two year"
                    ]
                )

                paperless = st.selectbox(
                    "Paperless Billing",
                    ["No", "Yes"]
                )

                payment = st.selectbox(
                    "Payment Method",
                    [
                        "Electronic check",
                        "Mailed check",
                        "Bank transfer (automatic)",
                        "Credit card (automatic)"
                    ]
                )

                monthly = st.number_input(
                    "Monthly Charges ($)",
                    min_value=0.0,
                    value=70.0
                )

                if tenure == 0:

                    total = 0.0

                else:

                    total = st.number_input(
                        "Total Charges ($)",
                        min_value=0.0,
                        value=840.0
                    )

        st.subheader("Telecommunication Services")

        with st.container(border=True):

            col3, col4 = st.columns(2)

            with col3:

                phone = st.selectbox(
                    "Phone Service",
                    ["Yes", "No"]
                )

                if phone == "Yes":

                    lines = st.selectbox(
                        "Multiple Lines",
                        ["Yes", "No"]
                    )

                else:

                    lines = "No phone service"

                internet = st.selectbox(
                    "Internet Service",
                    ["DSL", "Fiber optic", "No"]
                )

                if internet == "No":

                    options = ["No internet service"]

                else:

                    options = ["No", "Yes"]

                security = st.selectbox(
                    "Online Security",
                    options
                )

                backup = st.selectbox(
                    "Online Backup",
                    options
                )

            with col4:

                protection = st.selectbox(
                    "Device Protection",
                    options
                )

                support = st.selectbox(
                    "Technical Support",
                    options
                )

                tv = st.selectbox(
                    "Streaming TV",
                    options
                )

                movies = st.selectbox(
                    "Streaming Movies",
                    options
                )


    # Convert input values into DataFrame

    customer = {

        "gender": gender,

        "SeniorCitizen": int(senior == "Yes"),

        "Partner": partner,

        "Dependents": dependents,

        "tenure": tenure,

        "PhoneService": phone,

        "MultipleLines": lines,

        "InternetService": internet,

        "OnlineSecurity": security,

        "OnlineBackup": backup,

        "DeviceProtection": protection,

        "TechSupport": support,

        "StreamingTV": tv,

        "StreamingMovies": movies,

        "Contract": contract,

        "PaperlessBilling": paperless,

        "PaymentMethod": payment,

        "MonthlyCharges": monthly,

        "TotalCharges": total

    }

    customer_df = pd.DataFrame([customer])


    # Prediction result section

    with right:

        st.subheader("Prediction Results")

        st.markdown("""
        <div style="margin-top:20px;"></div>
        """, unsafe_allow_html=True)

        predict_button = st.button(
            "🚀 PREDICT CUSTOMER CHURN",
            use_container_width=True
        )

        if predict_button:

            prediction = int(
                model.predict(customer_df)[0]
            )

            probability = float(
                model.predict_proba(customer_df)[0][1]
            )

            st.session_state["prediction"] = prediction

            st.session_state["probability"] = probability

            st.session_state["submitted_customer"] = (
                customer.copy()
            )


        if "prediction" in st.session_state:

            prediction = st.session_state["prediction"]

            probability = st.session_state["probability"]

            submitted = st.session_state[
                "submitted_customer"
            ]

            if submitted != customer:

                st.warning(
                    "Inputs have changed. Click Predict again."
                )

            show_gauge(probability, prediction)

            c1, c2 = st.columns(2)

            c1.metric(
                "Churn Score",
                f"{probability:.2%}"
            )

            c2.metric(
                "Retention Score",
                f"{1 - probability:.2%}"
            )

            st.caption(
                "Model scores are estimates, "
                "not guaranteed probabilities."
            )

            st.divider()

            st.subheader("Customer Retention Recommendations")

            recommendations = get_recommendations(
                submitted,
                prediction
            )

            for action in recommendations:

                st.markdown(f"""
<div class="recommendation-card">
    ✓ &nbsp; {action}
</div>
""", unsafe_allow_html=True)

            st.caption(
                "Recommendations are rule-based suggestions."
            )

            report = pd.DataFrame([submitted])

            report["Churn Score"] = probability

            report["Predicted Churn"] = (
                "Yes" if prediction == 1 else "No"
            )

            report["Recommendations"] = (
                "; ".join(recommendations)
            )

            st.download_button(
                "📥 Download Customer Report",
                data=report.to_csv(index=False),
                file_name="customer_prediction.csv",
                mime="text/csv",
                use_container_width=True
            )

        else:

            st.markdown("""
<div class="result-card">

<h2 style="color:#38bdf8;">
    AWAITING PREDICTION
</h2>

<p style="font-size:65px;">
    📡
</p>

<p>
    Enter customer information and click the
    prediction button to analyze churn risk.
</p>

</div>
""", unsafe_allow_html=True)


# =============================================
# TAB 2 - CUSTOMER ANALYTICS
# =============================================

with tab2:

    st.header("Customer Analytics Dashboard")

    dataset_path = ROOT / "Telco_Customer_Churn.csv"

    if dataset_path.exists():

        df = pd.read_csv(dataset_path)

        col1, col2 = st.columns(2)

        contracts = df["Contract"].unique().tolist()

        internet_types = (
            df["InternetService"].unique().tolist()
        )

        selected_contracts = col1.multiselect(
            "Filter Contract Type",
            contracts,
            default=contracts
        )

        selected_internet = col2.multiselect(
            "Filter Internet Service",
            internet_types,
            default=internet_types
        )

        df = df[
            df["Contract"].isin(selected_contracts) &
            df["InternetService"].isin(selected_internet)
        ].copy()

        if df.empty:

            st.warning("No matching customers.")

        else:

            total_customers = len(df)

            churned = (df["Churn"] == "Yes").sum()

            retained = (df["Churn"] == "No").sum()

            churn_rate = churned / total_customers * 100

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Total Customers",
                total_customers
            )

            c2.metric(
                "Churned Customers",
                int(churned)
            )

            c3.metric(
                "Retained Customers",
                int(retained)
            )

            c4.metric(
                "Churn Rate",
                f"{churn_rate:.2f}%"
            )

            st.divider()

            df["ChurnFlag"] = (
                df["Churn"] == "Yes"
            ).astype(int)

            left, right = st.columns(2)

            with left:

                st.subheader("Customer Churn Distribution")

                st.bar_chart(
                    df["Churn"].value_counts(),
                    color="#38bdf8"
                )

                st.subheader("Churn Rate by Internet Service (%)")

                st.bar_chart(
                    df.groupby("InternetService")[
                        "ChurnFlag"
                    ].mean() * 100,
                    color="#38bdf8"
                )

            with right:

                st.subheader("Churn Rate by Contract (%)")

                st.bar_chart(
                    df.groupby("Contract")[
                        "ChurnFlag"
                    ].mean() * 100,
                    color="#f87171"
                )

                st.subheader("Churn Rate by Payment Method (%)")

                st.bar_chart(
                    df.groupby("PaymentMethod")[
                        "ChurnFlag"
                    ].mean() * 100,
                    color="#a78bfa"
                )

            st.divider()

            st.subheader("Tenure vs Monthly Charges")

            st.scatter_chart(
                df,
                x="tenure",
                y="MonthlyCharges",
                color="Churn"
            )

            st.subheader("Customer Dataset")

            st.dataframe(
                df.drop(columns=["ChurnFlag"]),
                use_container_width=True,
                hide_index=True
            )

    else:

        st.warning("Dataset file was not found.")


# =============================================
# TAB 3 - SHAP EXPLAINABLE AI
# =============================================

with tab3:

    st.header("Explainable Artificial Intelligence")

    st.write(
        "Understand which customer features have the "
        "greatest influence on our model's predictions."
    )

    shap_path = ROOT / "shap_importance.csv"

    if shap_path.exists():

        importance = pd.read_csv(shap_path)

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        c1, c2 = st.columns(2)

        c1.metric(
            "Most Influential Feature",
            importance.iloc[0]["Feature"]
        )

        c2.metric(
            "Features Analyzed",
            len(importance)
        )

        st.divider()

        st.subheader("SHAP Global Feature Importance")

        st.bar_chart(
            importance.set_index("Feature")["Importance"],
            color="#38bdf8",
            horizontal=True
        )

        st.subheader("Feature Importance Table")

        st.dataframe(
            importance,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "📥 Download SHAP Report",
            data=importance.to_csv(index=False),
            file_name="shap_feature_importance.csv",
            mime="text/csv"
        )

        st.caption(
            "SHAP explains model influence, not necessarily "
            "the actual causes of customer churn."
        )

    else:

        st.warning(
            "shap_importance.csv was not found. "
            "Run the SHAP code in your Jupyter Notebook."
        )


# =============================================
# TAB 4 - BULK CUSTOMER PREDICTION
# =============================================

with tab4:

    st.header("Bulk Customer Churn Prediction")

    st.write(
        "Upload a CSV file to predict churn "
        "for multiple customers at once."
    )

    template = pd.DataFrame(columns=features)

    st.download_button(
        "📥 Download CSV Template",
        data=template.to_csv(index=False),
        file_name="customer_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload Customer CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            bulk_df = pd.read_csv(uploaded_file)

            missing_columns = [
                col for col in features
                if col not in bulk_df.columns
            ]

            if missing_columns:

                st.error(
                    "Missing columns: " +
                    ", ".join(missing_columns)
                )

            elif bulk_df.empty:

                st.warning("The uploaded dataset is empty.")

            else:

                X_bulk = bulk_df[features].copy()

                numeric = [
                    "SeniorCitizen",
                    "tenure",
                    "MonthlyCharges",
                    "TotalCharges"
                ]

                for col in numeric:

                    X_bulk[col] = pd.to_numeric(
                        X_bulk[col],
                        errors="coerce"
                    )

                X_bulk.loc[
                    (X_bulk["tenure"] == 0) &
                    (X_bulk["TotalCharges"].isna()),
                    "TotalCharges"
                ] = 0

                if X_bulk.isna().any().any():

                    st.error(
                        "Uploaded dataset contains missing "
                        "or invalid values."
                    )

                elif not np.isfinite(
                    X_bulk[numeric].to_numpy()
                ).all():

                    st.error("Invalid numerical values.")

                else:

                    predictions = model.predict(X_bulk)

                    probabilities = model.predict_proba(
                        X_bulk
                    )[:, 1]

                    bulk_df["Churn Score"] = probabilities

                    bulk_df["Predicted Churn"] = np.where(
                        predictions == 1,
                        "Yes",
                        "No"
                    )

                    bulk_df["Recommendations"] = [

                        "; ".join(
                            get_recommendations(
                                row,
                                int(pred)
                            )
                        )

                        for (_, row), pred in zip(
                            X_bulk.iterrows(),
                            predictions
                        )

                    ]

                    total = len(bulk_df)

                    churn = int(
                        (predictions == 1).sum()
                    )

                    stay = int(
                        (predictions == 0).sum()
                    )

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Total Customers", total)

                    c2.metric("Predicted Churn", churn)

                    c3.metric("Predicted Stay", stay)

                    st.subheader("Prediction Distribution")

                    st.bar_chart(
                        bulk_df[
                            "Predicted Churn"
                        ].value_counts(),
                        color="#38bdf8"
                    )

                    bulk_df = bulk_df.sort_values(
                        by="Churn Score",
                        ascending=False
                    )

                    st.subheader("Customer Prediction Report")

                    st.dataframe(
                        bulk_df,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "📥 Download Complete Prediction Report",
                        data=bulk_df.to_csv(index=False),
                        file_name="bulk_churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =============================================
# FOOTER
# =============================================

# =============================================
# FOOTER
# =============================================

st.markdown(
    """
<div style="
    text-align: center;
    color: #94a3b8;
    font-size: 16px;
    margin-top: 60px;
    padding: 25px;
    border-top: 1px solid #164e63;
">
    <span style="
        color: #38bdf8;
        font-size: 22px;
        font-weight: bold;
        text-shadow: 0 0 10px #0284c7;
    ">
        Developed by Rehan Ahmed
    </span>
    <br>
    Telecom Customer Churn Intelligence
    <br>
    Machine Learning Capstone Project
</div>
""",
    unsafe_allow_html=True
)