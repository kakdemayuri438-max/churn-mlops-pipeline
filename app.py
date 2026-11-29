from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="Customer Churn MLOps API")
model = joblib.load("model.pkl")

class CustomerData(BaseModel):
    tenure: float
    monthly_charges: float
    total_charges: float
    support_calls: float

@app.get("/")
def health_check():
    return {"status": "healthy", "model": "RandomForest Churn v1"}

@app.post("/predict")
def predict_churn(data: CustomerData):
    features = np.array([[data.tenure, data.monthly_charges, data.total_charges, data.support_calls]])
    prediction = model.predict(features)
    result = "Customer Will Leave (Churn)" if prediction[0] == 1 else "Customer Will Stay"
    return {"churn_prediction": int(prediction[0]), "result": result}
