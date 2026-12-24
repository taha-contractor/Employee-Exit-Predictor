from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import pandas as pd
from schemas import EmployeeInput, PredictionOutput

app = FastAPI(title="HR Attrition Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("../model/model.pkl")

SALARY_MAP = {"low": 0, "medium": 1, "high": 2}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictionOutput)
def predict(emp: EmployeeInput):
    df = pd.DataFrame([{
        "satisfaction_level": emp.satisfaction_level,
        "last_evaluation": emp.last_evaluation,
        "number_project": emp.number_project,
        "average_monthly_hours": emp.average_monthly_hours,
        "time_spend_company": emp.time_spend_company,
        "work_accident": emp.work_accident,
        "promotion_last_5years": emp.promotion_last_5years,
        "department": emp.department,
        "salary": SALARY_MAP[emp.salary],
    }])
    prob = float(model.predict_proba(df)[0][1])
    will_leave = int(prob >= 0.5)
    risk = "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low"
    return PredictionOutput(
        will_leave=will_leave,
        probability=round(prob, 4),
        risk_label=risk,
    )