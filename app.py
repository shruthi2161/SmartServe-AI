import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="SmartServe AI",
    page_icon="🍽️",
    layout="wide"
)

# -------------------------------------------------
# CUSTOM CSS
# -------------------------------------------------

st.markdown("""
<style>

[data-testid="stAppViewContainer"]{
background:linear-gradient(135deg,#020617,#0f172a,#111827);
}

[data-testid="stHeader"]{
background:transparent;
}

.main-title{
text-align:center;
font-size:60px;
font-weight:bold;
color:#38bdf8;
text-shadow:0px 0px 20px #38bdf8;
letter-spacing:2px;
}

.subtitle{
text-align:center;
font-size:20px;
color:white;
margin-bottom:30px;
}

[data-testid="metric-container"]{
background:#111827;
border:1px solid #38bdf8;
padding:18px;
border-radius:15px;
box-shadow:0px 0px 12px rgba(56,189,248,0.4);
}

.stButton>button{
background:#0ea5e9;
color:white;
border-radius:12px;
border:none;
height:45px;
font-weight:bold;
}

.stDownloadButton>button{
background:#16a34a;
color:white;
border-radius:12px;
font-weight:bold;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# TITLE
# -------------------------------------------------

st.markdown("""
<div class="main-title">
🍽️ SmartServe AI
</div>

<div class="subtitle">
AI Powered Food Waste Prediction &
Resource Optimization Platform
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

st.sidebar.title("⚙️ SmartServe AI")

st.sidebar.success("System Status : Active")

st.sidebar.info("""
Features

✅ Dashboard

✅ AI Recommendation

✅ ML Prediction

✅ Waste Analysis

✅ Reports

✅ Dataset Viewer
""")

# -------------------------------------------------
# LOAD DATASET
# -------------------------------------------------

df = pd.read_excel(
    "dataset/smartserve_dataset.xlsx",
    engine="openpyxl"
)

df.columns = df.columns.str.strip()

df["Food Waste"] = (
    df["Meals_prepared"]
    - df["Meals_Consumed"]
)
# -------------------------------------------------
# METRICS
# -------------------------------------------------

total_attendance = df["Attendance"].sum()
total_prepared = df["Meals_prepared"].sum()
total_consumed = df["Meals_Consumed"].sum()
total_waste = df["Food Waste"].sum()

waste_percentage = (
    total_waste / total_prepared
) * 100

st.success("✅ Dataset Loaded Successfully")

# -------------------------------------------------
# DASHBOARD
# -------------------------------------------------

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "👨‍🎓 Attendance",
    int(total_attendance)
)

col2.metric(
    "🍽️ Meals Prepared",
    int(total_prepared)
)

col3.metric(
    "✅ Meals Consumed",
    int(total_consumed)
)

col4.metric(
    "♻️ Food Waste",
    int(total_waste)
)

st.divider()

# -------------------------------------------------
# WASTE ANALYSIS
# -------------------------------------------------

st.header("📊 Waste Analysis")

st.metric(
    "Food Waste Percentage",
    f"{waste_percentage:.2f}%"
)

if waste_percentage > 10:
    st.error("⚠️ High Food Waste Detected")

elif waste_percentage > 5:
    st.warning("⚠️ Moderate Food Waste")

else:
    st.success("✅ Food Waste Under Control")

# -------------------------------------------------
# AI RECOMMENDATION
# -------------------------------------------------

with st.expander(
    "🤖 AI Recommendation",
    expanded=True
):

    if waste_percentage > 10:

        st.error("""
Reduce meal preparation by 10–15%.

Monitor attendance more carefully.

Use attendance history before cooking.
""")

    elif waste_percentage > 5:

        st.warning("""
Prepare meals according to attendance trend.

Avoid over production.

Monitor weekends separately.
""")

    else:

        st.success("""
Current strategy is effective.

Food waste is under control.

Continue same planning.
""")

# -------------------------------------------------
# MACHINE LEARNING
# -------------------------------------------------

st.header("🚀 ML Prediction Center")

X = np.array(
    df["Attendance"]
).reshape(-1,1)

y = np.array(
    df["Meals_prepared"]
)

model = LinearRegression()

model.fit(X,y)

future_attendance = int(
    df["Attendance"].tail(7).mean()
)

predicted_meals = int(
    model.predict(
        [[future_attendance]]
    )[0]
)

expected_waste = int(
    predicted_meals * 0.05
)

c1,c2,c3 = st.columns(3)

c1.metric(
    "Predicted Attendance",
    future_attendance
)

c2.metric(
    "Recommended Meals",
    predicted_meals
)

c3.metric(
    "Expected Waste",
    expected_waste
)

st.success(
    "Prediction Generated using Linear Regression Model"
)
# -------------------------------------------------
# RESOURCE OPTIMIZATION
# -------------------------------------------------

st.divider()

st.header("🎯 Resource Optimization")

saved_meals = int(total_waste * 0.50)

col1, col2 = st.columns(2)

col1.metric(
    "Potential Meals Saved",
    saved_meals
)

col2.metric(
    "Waste Reduction Target",
    "50%"
)

st.info("""
The AI system recommends preparing meals based on
historical attendance trends to minimize food waste
and improve kitchen resource utilization.
""")

# -------------------------------------------------
# CHARTS
# -------------------------------------------------

st.divider()

st.header("📈 Attendance Trend")

st.line_chart(df["Attendance"])

st.divider()

st.header("🍽 Meals Prepared vs Meals Consumed")

st.line_chart(
    df[
        [
            "Meals_prepared",
            "Meals_Consumed"
        ]
    ]
)

# -------------------------------------------------
# PIE CHART
# -------------------------------------------------

st.divider()

st.header("🥧 Food Distribution")

fig, ax = plt.subplots(figsize=(7,7))

colors = [
    "#22c55e",
    "#ef4444"
]

ax.pie(
    [
        total_consumed,
        total_waste
    ],
    labels=[
        "Meals Consumed",
        "Food Waste"
    ],
    autopct="%1.1f%%",
    startangle=90,
    colors=colors,
    shadow=True
)

ax.axis("equal")

st.pyplot(fig)

# -------------------------------------------------
# DATASET
# -------------------------------------------------

st.divider()

with st.expander(
    "📋 View Complete Dataset",
    expanded=False
):

    st.dataframe(
        df,
        use_container_width=True
    )

# -------------------------------------------------
# DOWNLOAD REPORT
# -------------------------------------------------

csv = df.to_csv(
    index=False
)

st.download_button(
    label="📥 Download Report",
    data=csv,
    file_name="SmartServe_Report.csv",
    mime="text/csv"
)

# -------------------------------------------------
# PROJECT INFORMATION
# -------------------------------------------------

st.divider()

with st.expander(
    "ℹ About SmartServe AI",
    expanded=False
):

    st.markdown("""
### SmartServe AI

SmartServe AI is an AI-powered Food Waste Prediction &
Resource Optimization Platform.

### Features

- Dashboard Analytics
- Waste Analysis
- AI Recommendation
- Machine Learning Prediction
- Resource Optimization
- Food Distribution Pie Chart
- Dataset Preview
- CSV Report Download

### Machine Learning

Algorithm Used:

**Linear Regression**

### Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- OpenPyXL
""")

# -------------------------------------------------
# FOOTER
# -------------------------------------------------

st.divider()

st.markdown(
"""
<center>

### 🚀 Developed by

**Yakkala Shruthi Lakshmi**

B.Tech CSE (IoT)

GITAM University

SmartServe AI © 2026

</center>
""",
unsafe_allow_html=True
)
