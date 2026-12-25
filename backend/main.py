from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import io
from db import init_db, save_prediction, save_predictions_bulk, get_history
from schemas import EmployeeInput, PredictionOutput
from explain import explain_instance

app = FastAPI(title="HR Attrition Prediction API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # tighten in production
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---- Load model once at startup ----
MODEL_PATH = BASE_DIR.parent / "model" / "model.pkl"
model = joblib.load(MODEL_PATH)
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
        "algorithm": "Bagging ensemble of 500 decision trees",
        "params": {
            "n_estimators": 500,
            "max_depth": 20,
            "min_samples_leaf": 2,
            "class_weight": "balanced",
        },
        "metrics": {
            "cv_roc_auc": 0.992,
            "test_roc_auc": 0.992,
            "accuracy": 0.99,
            "precision_left": 0.99,
            "recall_left": 0.96,
            "f1_left": 0.98,
        },
        "confusion_matrix": {
            "true_stay_pred_stay": 2281,
            "true_stay_pred_leave": 5,
            "true_leave_pred_stay": 29,
            "true_leave_pred_leave": 685,
        },
        "feature_importance": [
            {"feature": "satisfaction_level", "importance": 0.2904},
            {"feature": "time_spend_company", "importance": 0.2435},
            {"feature": "average_monthly_hours", "importance": 0.1573},
            {"feature": "number_project", "importance": 0.1473},
            {"feature": "last_evaluation", "importance": 0.1299},
            {"feature": "work_accident", "importance": 0.0113},
            {"feature": "department_technical", "importance": 0.0038},
            {"feature": "department_sales", "importance": 0.0033},
            {"feature": "department_support", "importance": 0.0025},
            {"feature": "promotion_last_5years", "importance": 0.0021},
        ],
        "training_data": {
            "source": "HR_Data.csv",
            "rows": 14999,
            "features": 9,
            "target": "left",
            "class_balance": "76% stay / 24% leave",
        },
        "limitations": [
            "Single-company dataset; generalizability unknown",
            "Duplicate rows retained by design (~3,000 exact duplicates)",
            "No threshold tuning; 0.5 cutoff used",
            "Ensemble hyperparameters tuned on a limited grid",
        ],
    }

@app.get("/analytics")
def analytics():
    rows = get_history(limit=5000)
    if not rows:
        return {
            "total": 0,
            "risk_distribution": [],
            "by_department": [],
            "avg_probability": 0,
            "trend": [],
        }

    # Risk distribution
    risk_counts = {"Low": 0, "Medium": 0, "High": 0}
    for r in rows:
        risk_counts[r["risk_label"]] = risk_counts.get(r["risk_label"], 0) + 1

    # By department
    dept = {}
    for r in rows:
        d = r["department"]
        dept[d] = dept.get(d, 0) + 1
    by_dept = sorted(
        [{"department": k, "count": v} for k, v in dept.items()],
        key=lambda x: x["count"], reverse=True,
    )

    # Average probability
    avg_prob = sum(r["probability"] for r in rows) / len(rows)

    # Trend: last 20 predictions (chronological; rows are ordered newest-first)
    trend = [
        {
            "time": r["created_at"][11:19],
            "probability": r["probability"],
        }
        for r in reversed(rows[:20])
    ]

    return {
        "total": len(rows),
        "risk_distribution": [
            {"name": k, "value": v} for k, v in risk_counts.items()
        ],
        "by_department": by_dept,
        "avg_probability": round(avg_prob, 4),
        "trend": trend,
    }

@app.post("/predict/batch")
async def predict_batch(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:
        return {"error": f"Could not parse CSV: {e}"}

    required = [
        "satisfaction_level", "last_evaluation", "number_project",
        "average_monthly_hours", "time_spend_company",
        "work_accident", "promotion_last_5years",
        "department", "salary",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        return {"error": f"Missing columns: {missing}"}

    # Normalize and encode salary as ordinal (same mapping used in training)
    df_in = df.copy()
    df_in["department"] = df_in["department"].astype(str).str.strip()
    df_in["salary"] = df_in["salary"].astype(str).str.strip().str.lower().map(SALARY_MAP)
    if df_in["salary"].isna().any():
        return {"error": "salary must be one of: low, medium, high"}

    probs = model.predict_proba(df_in[required])[:, 1]
    df["probability"] = probs.round(4)
    df["will_leave"] = (probs >= 0.5).astype(int)
    df["risk_label"] = [_risk_label(float(p)) for p in probs]

    # Save each scored row to SQLite so History + Dashboard include it
    bulk_rows = []
    for _, r in df.iterrows():
        bulk_rows.append({
            "satisfaction_level": float(r["satisfaction_level"]),
            "last_evaluation": float(r["last_evaluation"]),
            "number_project": int(r["number_project"]),
            "average_monthly_hours": int(r["average_monthly_hours"]),
            "time_spend_company": int(r["time_spend_company"]),
            "work_accident": int(r["work_accident"]),
            "promotion_last_5years": int(r["promotion_last_5years"]),
            "department": str(r["department"]),
            "salary": str(r["salary"]),
            "probability": float(r["probability"]),
            "will_leave": int(r["will_leave"]),
            "risk_label": str(r["risk_label"]),
        })
    save_predictions_bulk(bulk_rows)

    out = io.StringIO()
    df.to_csv(out, index=False)

    return {
        "rows": len(df),
        "high_risk": int((df["risk_label"] == "High").sum()),
        "medium_risk": int((df["risk_label"] == "Medium").sum()),
        "low_risk": int((df["risk_label"] == "Low").sum()),
        "csv": out.getvalue(),
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)