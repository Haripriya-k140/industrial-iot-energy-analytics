
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import joblib
import pandas as pd

app = FastAPI(
    title="Industrial Energy Analytics API",
    description="AI/ML Industrial Anomaly Detection",
    version="1.0"
)

model = joblib.load("models/anomaly_detector.joblib")
scaler = joblib.load("models/scaler.joblib")
features = joblib.load("models/features.joblib")
score_bounds = joblib.load("models/score_bounds.joblib")

rated_power = {
    "Chiller-01": 280,
    "Compressor-02": 120,
    "Pump-03": 45
}

class MachineData(BaseModel):
    asset_id: str
    power_kw: float
    flow_rate: float
    supply_temp_c: float
    return_temp_c: float
    pressure_bar: float

def predict_machine(data):

    if data.asset_id not in rated_power:
        raise HTTPException(status_code=400, detail="Unknown asset_id")

    if data.power_kw < 0 or data.flow_rate <= 0:
        raise HTTPException(status_code=400, detail="Invalid power or flow rate")

    load_ratio = data.power_kw / rated_power[data.asset_id]
    delta_t = data.return_temp_c - data.supply_temp_c
    specific_energy = data.power_kw / (data.flow_rate + 1e-5)

    input_data = pd.DataFrame([{
        "load_ratio": load_ratio,
        "delta_t": delta_t,
        "specific_energy": specific_energy,
        "pressure_bar": data.pressure_bar,
        "sensor_freeze": 0
    }])[features]

    scaled_data = scaler.transform(input_data)

    raw_score = -model.decision_function(scaled_data)[0]

    anomaly_score = (
        (raw_score - score_bounds["min"]) /
        (score_bounds["max"] - score_bounds["min"])
    )

    anomaly_score = max(0.0, min(1.0, float(anomaly_score)))

    if anomaly_score < 0.50:
        classification = "NORMAL"
    elif anomaly_score < 0.75:
        classification = "WARNING"
    else:
        classification = "CRITICAL"

    return {
        "asset_id": data.asset_id,
        "anomaly_score": round(anomaly_score, 4),
        "raw_score": round(float(raw_score), 4),
        "classification": classification
    }

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/api/v1/diagnose")
def diagnose_machine(data: MachineData):
    return predict_machine(data)

@app.post("/api/v1/batch-audit")
def batch_audit(records: List[MachineData]):
    results = [predict_machine(record) for record in records]

    return {
        "total_records": len(records),
        "results": results
    }
