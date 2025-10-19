from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd

app = FastAPI(title="AgroVisionAI API", version="1.0")

class DummyModel:
    def predict(self, X):
        return [2.5 + 0.1 * (x.get("soil_nitrogen", 10)) for x in X.to_dict('records')]

model = DummyModel()

class PredictReq(BaseModel):
    features: dict

@app.post("/predict-yield")
def predict(req: PredictReq):
    df = pd.DataFrame([req.features])
    pred = model.predict(df)
    return {"predicted_yield": float(pred[0])}

@app.get("/")
def root():
    return {"message": "Welcome to AgroVisionAI API"}
