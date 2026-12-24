from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd

from schemas import EmployeeInput, PredictionOutput
from explain import explain_instance
from db import init_db, save_prediction, get_history

app = FastAPI(title="HR Attrition Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load model once at startup ----
model = joblib.load("../model/model.pkl")
FEATURE_NAMES = list(model.named_steps["pre"].get_feature_names_out())
SALARY_MAP = {"low": 0, "medium": 1, "high": 2}

# ---- Create DB table at startup ----
init_db()


# ---- Request / response models ----
class ExplainOutput(BaseModel):
    will_leave: int
    probability: float
    risk_label: str
    top_drivers: list[dict]


# ---- Helpers ----
def _to_dataframe(emp: EmployeeInput) -> pd.DataFrame:
    return pd.DataFrame([{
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


def _risk_label(prob: float) -> str:
    return "High" if prob >= 0.7 else "Medium" if prob >= 0.4 else "Low"


# ---- Endpoints ----
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionOutput)
def predict(emp: EmployeeInput):
    df = _to_dataframe(emp)
    prob = float(model.predict_proba(df)[0][1])
    will_leave = int(prob >= 0.5)
    risk = _risk_label(prob)

    # Enhancement 2: persist to SQLite
    save_prediction(emp.model_dump(), round(prob, 4), will_leave, risk)

    return PredictionOutput(
        will_leave=will_leave,
        probability=round(prob, 4),
        risk_label=risk,
    )


@app.post("/predict/explain", response_model=ExplainOutput)
def predict_explain(emp: EmployeeInput):
    df = _to_dataframe(emp)
    prob = float(model.predict_proba(df)[0][1])
    will_leave = int(prob >= 0.5)
    risk = _risk_label(prob)
    drivers = explain_instance(model, df, FEATURE_NAMES)

    save_prediction(emp.model_dump(), round(prob, 4), will_leave, risk)

    return ExplainOutput(
        will_leave=will_leave,
        probability=round(prob, 4),
        risk_label=risk,
        top_drivers=drivers,
    )


@app.get("/history")
def history(limit: int = 50):
    return get_history(limit)


@app.get("/model-info")
def model_info():
    return {
        "model": "RandomForestClassifier (tuned)",
        "params": {
            "n_estimators": 500,
            "max_depth": 20,
            "min_samples_leaf": 2,
        },
        "cv_roc_auc": 0.992,
        "test_roc_auc": 0.992,
        "precision_left": 0.99,
        "recall_left": 0.96,
        "f1_left": 0.98,
        "feature_importance": {
            "satisfaction_level": 0.2904,
            "time_spend_company": 0.2435,
            "average_monthly_hours": 0.1573,
            "number_project": 0.1473,
            "last_evaluation": 0.1299,
        },
        "training_data": "HR_Data.csv (~15k rows, 10 features)",
        "limitations": [
            "Single-company dataset; generalizability unknown",
            "Duplicates retained by design",
            "No threshold tuning; 0.5 cutoff used",
        ],
    }