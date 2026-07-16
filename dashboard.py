import streamlit as st
import pandas as pd

st.title("Anomaly Intelligence Dashboard")

df = pd.read_csv("elite_anomaly_output.csv")

st.subheader("Risk Distribution")
st.bar_chart(df["risk_level"].value_counts())

st.subheader("High Risk Records")
high_risk = df[df["risk_level"] == "High"]
st.dataframe(high_risk)

st.subheader("Top Feature Causing Anomaly")
st.write(high_risk["top_feature"].value_counts())
