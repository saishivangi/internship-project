from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import joblib
import json

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load('diabetes_rf.pkl')
scaler = joblib.load('scaler.pkl')

class DiabetesInput(BaseModel):
    num_preg: float
    glucose_conc: float
    diastolic_bp: float
    thickness: float
    insulin: float
    bmi: float
    diab_pred: float
    age: float

@app.get("/")
def get_index():
    return FileResponse("index.html")

@app.post("/predict")
def predict(data: DiabetesInput):
    input_data = np.array([[data.num_preg, data.glucose_conc, data.diastolic_bp, 
                            data.thickness, data.insulin, data.bmi, 
                            data.diab_pred, data.age]])
    scaled_data = scaler.transform(input_data)
    probabilities = model.predict_proba(scaled_data)[0]
    diabetes_prob = probabilities[1] * 100
    prediction = int(diabetes_prob > 50)
    
    return {
        "probability": float(diabetes_prob),
        "prediction": "Diabetic" if prediction == 1 else "Non-Diabetic",
        "risk_level": "High" if diabetes_prob > 70 else "Moderate" if diabetes_prob > 40 else "Low"
    }

@app.get("/metrics")
def get_metrics():
    with open('metrics.json', 'r') as f:
        metrics = json.load(f)
    return metrics

@app.get("/confusion_matrix")
def get_cm():
    return FileResponse("confusion_matrix.png", media_type="image/png")

@app.get("/roc_curve")
def get_roc():
    return FileResponse("roc_curve.png", media_type="image/png")

# --- NEW ENDPOINTS ---
@app.get("/comparison_graph")
def get_comparison():
    return FileResponse("comparison_graph.png", media_type="image/png")

@app.get("/loss_curve")
def get_loss():
    return FileResponse("loss_curve.png", media_type="image/png")