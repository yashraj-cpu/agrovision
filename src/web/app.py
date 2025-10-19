import streamlit as st
import requests

st.set_page_config(page_title="AgroVisionAI", page_icon="🌾")
st.title("🌾 AgroVisionAI Dashboard")

st.header("Yield Prediction Demo")
soil = st.number_input("Soil Nitrogen (ppm)", value=10.0)
rain = st.number_input("Rainfall (mm)", value=50.0)
temp = st.number_input("Avg Temp (°C)", value=25.0)

if st.button("Predict Yield"):
    payload = {"features": {"soil_nitrogen": soil, "rainfall": rain, "avg_temp": temp}}
    try:
        r = requests.post("http://api:8000/predict-yield", json=payload, timeout=5)
        if r.ok:
            st.success(f"Predicted Yield: {r.json()['predicted_yield']:.2f} tons/hectare")
        else:
            st.error("API error: " + r.text)
    except Exception as e:
        st.error("API not reachable. Start docker compose first.")
