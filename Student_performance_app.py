import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(page_title="Student Performance", layout="wide")

# ─────────────────────────────────────────────
# SAMPLE DATA (FIXED)
# ─────────────────────────────────────────────
@st.cache_data
def generate_sample_data(n=120):
    np.random.seed(42)

    attendance = np.random.randint(40, 100, n)
    math = np.random.randint(30, 100, n)
    physics = np.random.randint(30, 100, n)
    chemistry = np.random.randint(30, 100, n)
    english = np.random.randint(30, 100, n)
    cs = np.random.randint(30, 100, n)
    biology = np.random.randint(30, 100, n)

    total = (math + physics + chemistry + english + cs + biology)
    percentage = total / 6

    # 🔥 FIX: Ensure BOTH classes exist
    passed = (percentage >= 60).astype(int)

    df = pd.DataFrame({
        "Attendance": attendance,
        "Math": math,
        "Physics": physics,
        "Chemistry": chemistry,
        "English": english,
        "CS": cs,
        "Biology": biology,
        "Percentage": percentage,
        "Pass_Fail": passed
    })

    return df

# ─────────────────────────────────────────────
# TRAIN MODEL (SAFE)
# ─────────────────────────────────────────────
@st.cache_resource
def train_model(df):
    features = ["Attendance", "Math", "Physics", "Chemistry", "English", "CS", "Biology"]

    X = df[features]
    y = df["Pass_Fail"]

    # 🔥 FIX: check if both classes exist
    if len(y.unique()) < 2:
        st.error("Dataset must contain both Pass and Fail values ❌")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    model = LogisticRegression(max_iter=500)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))

    return model, scaler, acc, features

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
df = generate_sample_data()

# ─────────────────────────────────────────────
# TRAIN MODEL
# ─────────────────────────────────────────────
model, scaler, acc, features = train_model(df)

# ─────────────────────────────────────────────
# UI HEADER
# ─────────────────────────────────────────────
st.title("📊 Student Performance Analysis System")
st.write("Analyze student performance using Python + ML")

# ─────────────────────────────────────────────
# KPI METRICS
# ─────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Average Score", round(df["Percentage"].mean(), 1))
col3.metric("Model Accuracy", round(acc * 100, 1))

# ─────────────────────────────────────────────
# GRAPHS
# ─────────────────────────────────────────────

st.subheader("📊 Performance Graphs")

# Bar Chart
fig1 = px.bar(df, y="Percentage", title="Student Scores")
st.plotly_chart(fig1, use_container_width=True)

# Pie Chart
fig2 = px.pie(df, names="Pass_Fail", title="Pass vs Fail")
st.plotly_chart(fig2, use_container_width=True)

# Scatter
fig3 = px.scatter(df, x="Attendance", y="Percentage",
                  title="Attendance vs Performance")
st.plotly_chart(fig3, use_container_width=True)

# ─────────────────────────────────────────────
# PREDICTION
# ─────────────────────────────────────────────
st.subheader("🤖 Predict Student Result")

att = st.slider("Attendance", 0, 100, 75)
math = st.slider("Math", 0, 100, 70)
phy = st.slider("Physics", 0, 100, 70)
chem = st.slider("Chemistry", 0, 100, 70)
eng = st.slider("English", 0, 100, 70)
cs = st.slider("CS", 0, 100, 70)
bio = st.slider("Biology", 0, 100, 70)

if st.button("Predict"):
    input_data = np.array([[att, math, phy, chem, eng, cs, bio]])
    input_scaled = scaler.transform(input_data)

    result = model.predict(input_scaled)[0]

    if result == 1:
        st.success("✅ Student will PASS")
    else:
        st.error("❌ Student will FAIL")

# ─────────────────────────────────────────────
# DATA TABLE
# ─────────────────────────────────────────────
st.subheader("📋 Data Table")
st.dataframe(df)