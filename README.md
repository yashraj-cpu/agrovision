# 🌾 AgroVisionAI – Intelligent Crop Yield & Disease Prediction Platform

**AgroVisionAI** is an end-to-end ML + MLOps project demonstrating the full machine learning lifecycle — from data ingestion to cloud deployment.

## 🚀 Features
- Crop Yield Prediction (Regression)
- Leaf Disease Detection (CNN / Vision Transformer)
- Price Forecasting (LSTM / Prophet)
- Farmer Chatbot (BERT-based NLP)
- Clustering (Soil & Weather Segmentation)

## ⚙️ Tech Stack
Python, Scikit-learn, TensorFlow, PyTorch, Hugging Face, PySpark, Databricks, MLflow, Docker, Streamlit, AWS

## ▶️ Quick Start
Run the following commands:
    python setup_agrovisionai_full.py
    pip install -r requirements.txt
    docker compose -f infra/docker-compose.yml up --build

Then open:
- FastAPI → http://localhost:8000/docs  
- Streamlit → http://localhost:8501  
- MLflow → http://localhost:5000
