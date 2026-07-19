import streamlit as st
import joblib

model = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Shopping Mall Customer Segmentation")

income = st.number_input("Annual Income", min_value=0)
score = st.number_input("Spending Score", min_value=0, max_value=100)

if st.button("Predict"):
    data = scaler.transform([[income, score]])
    cluster = model.predict(data)
    st.success(f"Customer belongs to Cluster {cluster[0]}")
