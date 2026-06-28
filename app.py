import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main-title{
    text-align:center;
    font-size:42px;
    font-weight:bold;
    color:#0B5394;
}

.sub-title{
    text-align:center;
    font-size:18px;
    color:gray;
    margin-bottom:20px;
}

.stButton>button{
    width:100%;
    height:50px;
    background:#0B5394;
    color:white;
    font-size:18px;
    border-radius:10px;
}

.css-1d391kg{
    background:#F8F9FA;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load("credit_card_default_model.pkl")

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.markdown(
"<p class='main-title'>💳 Credit Card Default Prediction Dashboard</p>",
unsafe_allow_html=True
)

st.markdown(
"<p class='sub-title'>Predict whether a customer is likely to default on the next month's payment.</p>",
unsafe_allow_html=True
)

st.divider()

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("📋 Customer Details")

ID = st.sidebar.number_input(
    "Customer ID",
    min_value=1,
    value=1
)

LIMIT_BAL = st.sidebar.number_input(
    "Credit Limit",
    value=50000
)

SEX = st.sidebar.selectbox(
    "Gender",
    ["Female","Male"]
)

SEX = 0 if SEX=="Female" else 1

EDUCATION = st.sidebar.selectbox(
    "Education",
    [0,1,2,3,4]
)

MARRIAGE = st.sidebar.selectbox(
    "Marriage",
    [0,1,2,3]
)

AGE = st.sidebar.slider(
    "Age",
    18,
    80,
    30
)

st.sidebar.markdown("---")
st.sidebar.subheader("Repayment Status")

PAY_0 = st.sidebar.slider("PAY_0",-2,8,0)
PAY_2 = st.sidebar.slider("PAY_2",-2,8,0)
PAY_3 = st.sidebar.slider("PAY_3",-2,8,0)
PAY_4 = st.sidebar.slider("PAY_4",-2,8,0)
PAY_5 = st.sidebar.slider("PAY_5",-2,8,0)
PAY_6 = st.sidebar.slider("PAY_6",-2,8,0)

st.sidebar.markdown("---")
st.sidebar.subheader("Bill Amounts")

BILL_AMT1 = st.sidebar.number_input("BILL_AMT1",value=0)
BILL_AMT2 = st.sidebar.number_input("BILL_AMT2",value=0)
BILL_AMT3 = st.sidebar.number_input("BILL_AMT3",value=0)
BILL_AMT4 = st.sidebar.number_input("BILL_AMT4",value=0)
BILL_AMT5 = st.sidebar.number_input("BILL_AMT5",value=0)
BILL_AMT6 = st.sidebar.number_input("BILL_AMT6",value=0)

st.sidebar.markdown("---")
st.sidebar.subheader("Payment Amounts")

PAY_AMT1 = st.sidebar.number_input("PAY_AMT1",value=0)
PAY_AMT2 = st.sidebar.number_input("PAY_AMT2",value=0)
PAY_AMT3 = st.sidebar.number_input("PAY_AMT3",value=0)
PAY_AMT4 = st.sidebar.number_input("PAY_AMT4",value=0)
PAY_AMT5 = st.sidebar.number_input("PAY_AMT5",value=0)
PAY_AMT6 = st.sidebar.number_input("PAY_AMT6",value=0)

predict = st.sidebar.button(
    "🔍 Predict",
    use_container_width=True
)

# ---------------------------------------------------
# PREDICTION
# ---------------------------------------------------

if predict:

    data = pd.DataFrame({

        "ID":[ID],
        "LIMIT_BAL":[LIMIT_BAL],
        "SEX":[SEX],
        "EDUCATION":[EDUCATION],
        "MARRIAGE":[MARRIAGE],
        "AGE":[AGE],
        "PAY_0":[PAY_0],
        "PAY_2":[PAY_2],
        "PAY_3":[PAY_3],
        "PAY_4":[PAY_4],
        "PAY_5":[PAY_5],
        "PAY_6":[PAY_6],
        "BILL_AMT1":[BILL_AMT1],
        "BILL_AMT2":[BILL_AMT2],
        "BILL_AMT3":[BILL_AMT3],
        "BILL_AMT4":[BILL_AMT4],
        "BILL_AMT5":[BILL_AMT5],
        "BILL_AMT6":[BILL_AMT6],
        "PAY_AMT1":[PAY_AMT1],
        "PAY_AMT2":[PAY_AMT2],
        "PAY_AMT3":[PAY_AMT3],
        "PAY_AMT4":[PAY_AMT4],
        "PAY_AMT5":[PAY_AMT5],
        "PAY_AMT6":[PAY_AMT6]

    })

    prediction = model.predict(data)

    probability = model.predict_proba(data)

    safe = probability[0][0] * 100
    risk = probability[0][1] * 100
        # ==========================================
    # Dashboard Metrics
    # ==========================================

    st.subheader("📊 Prediction Dashboard")

    c1, c2, c3 = st.columns(3)

    with c1:
        if prediction[0] == 1:
            st.error("⚠ Default")
        else:
            st.success("✅ No Default")

    with c2:
        st.metric(
            "Risk Score",
            f"{risk:.2f}%"
        )

    with c3:
        st.metric(
            "Safe Score",
            f"{safe:.2f}%"
        )

    st.divider()

    # ==========================================
    # Gauge Meter
    # ==========================================

    st.subheader("🎯 Default Risk Gauge")

    gauge = go.Figure(go.Indicator(

        mode="gauge+number",

        value=risk,

        title={
            "text":"Default Probability (%)"
        },

        gauge={

            "axis":{
                "range":[0,100]
            },

            "bar":{
                "color":"darkblue"
            },

            "steps":[

                {
                    "range":[0,30],
                    "color":"lightgreen"
                },

                {
                    "range":[30,70],
                    "color":"gold"
                },

                {
                    "range":[70,100],
                    "color":"red"
                }

            ]

        }

    ))

    gauge.update_layout(height=400)

    st.plotly_chart(
        gauge,
        use_container_width=True
    )

    st.divider()

    # ==========================================
    # Probability Chart
    # ==========================================

    st.subheader("📈 Prediction Probability")

    probability_df = pd.DataFrame({

        "Class":[
            "No Default",
            "Default"
        ],

        "Probability":[
            safe,
            risk
        ]

    })

    fig = px.bar(

        probability_df,

        x="Class",

        y="Probability",

        color="Class",

        text="Probability"

    )

    fig.update_traces(

        texttemplate="%{text:.2f}%",

        textposition="outside"

    )

    fig.update_layout(

        height=400,

        xaxis_title="Prediction",

        yaxis_title="Probability (%)"

    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # ==========================================
    # Result
    # ==========================================

    if prediction[0] == 1:

        st.error("⚠ Customer is likely to Default")

        st.warning("""
High Risk Customer

✔ Review repayment history

✔ Reduce credit limit

✔ Monitor future transactions
""")

    else:

        st.success("✅ Customer is unlikely to Default")

        st.balloons()

        st.snow()

        st.info("""
Low Risk Customer

✔ Eligible for higher credit limit

✔ Continue current services

✔ Maintain regular monitoring
""")
            # ==========================================
    # Customer Details
    # ==========================================

    st.divider()

    st.subheader("📋 Customer Input Summary")

    st.dataframe(
        data,
        use_container_width=True
    )

    # ==========================================
    # Prediction Report
    # ==========================================

    report = data.copy()

    report["Prediction"] = (
        "Default"
        if prediction[0] == 1
        else
        "No Default"
    )

    report["Default Probability (%)"] = round(risk,2)
    report["Safe Probability (%)"] = round(safe,2)

    csv = report.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Prediction Report",
        data=csv,
        file_name="Credit_Card_Prediction_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

    # ==========================================
    # Dashboard Summary
    # ==========================================

    st.divider()

    st.subheader("📈 Dashboard Summary")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "Prediction",
            "Default" if prediction[0] == 1 else "No Default"
        )

    with c2:
        st.metric(
            "Risk",
            f"{risk:.2f}%"
        )

    with c3:
        st.metric(
            "Safe",
            f"{safe:.2f}%"
        )

    with c4:
        confidence = max(risk, safe)

        st.metric(
            "Confidence",
            f"{confidence:.2f}%"
        )

    # ==========================================
    # Footer
    # ==========================================

    st.divider()

    st.markdown("""
    ## 💳 Credit Card Default Prediction System

    ### Project Features

    ✔ Data Preprocessing

    ✔ Machine Learning Prediction

    ✔ Interactive Dashboard

    ✔ Probability Visualization

    ✔ Risk Gauge Meter

    ✔ Prediction Report Download

    ✔ Streamlit Deployment

    ---

    **Developed By**

    **Akhilandeshwari Ravula**

    Machine Learning | Data Science | Python | Streamlit

    """)