# Employee Exit Predictor

> Predict employee exit risk with a tuned Random Forest model (test ROC-AUC **0.992**), powered by a FastAPI backend, a React + Vite frontend, and SHAP-based explainability. Includes batch CSV scoring, prediction history, analytics dashboards, and a model card UI.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.x-green.svg)
![React](https://img.shields.io/badge/React-19-61DAFB.svg)
![Vite](https://img.shields.io/badge/Vite-8-646CFF.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Model Performance at a Glance](#model-performance-at-a-glance)
- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Backend API Reference](#backend-api-reference)
- [Frontend Views](#frontend-views)
- [Retraining the Model](#retraining-the-model)
- [Data Schema](#data-schema)
- [Configuration](#configuration)
- [Project Artifacts](#project-artifacts)
- [Limitations](#limitations)
- [License](#license)

---

## Overview

The **Employee Exit Prediction System** helps HR teams proactively identify employees at risk of leaving. Given an employee's profile (satisfaction, evaluation score, workload, tenure, department, salary, etc.), the system returns:

- **Exit probability** (0–1)
- **Leave / Stay prediction** (threshold 0.5)
- **Risk label** (Low / Medium / High)
- **Top SHAP drivers** explaining *why* the model made that prediction

It also supports **batch CSV scoring**, **prediction history**, an **analytics dashboard**, and a **model card** with metrics, feature importance, and confusion matrix.

The model was trained on ~15,000 employee records and achieves **test ROC-AUC 0.992** with **precision 0.99** and **recall 0.96** for leavers.

---

## Key Features

| Feature | Description |
|---|---|
| **Single prediction** | Enter employee details and get instant exit risk with SHAP explanations |
| **Batch prediction** | Upload a CSV with multiple employees; download scored results CSV |
| **Prediction history** | View past predictions stored in SQLite |
| **Analytics dashboard** | Risk distribution, predictions by department, probability trend charts |
| **Model card** | Model metrics, feature importance, confusion matrix, training data summary, limitations |
| **Explainability** | SHAP-driven top drivers per prediction |
| **REST API** | FastAPI backend with OpenAPI docs at `/docs` |
| **Reproducible training** | `model/train.py` retrains and exports `model.pkl` |

---

## Tech Stack

**Backend** (`/backend`)
- [FastAPI](https://fastapi.tiangolo.com/) — web framework
- [Uvicorn](https://www.uvicorn.org/) — ASGI server
- [scikit-learn](https://scikit-learn.org/) — model pipeline (ColumnTransformer + RandomForest)
- [pandas](https://pandas.pydata.org/) / [joblib](https://joblib.readthedocs.io/) — data handling & model serialization
- [SHAP](https://github.com/shap/shap) — explainability
- [SQLite](https://www.sqlite.org/) — prediction history storage (`predictions.db`)
- [Pydantic](https://docs.pydantic.dev/) — request/response validation

**Frontend** (`/frontend`)
- [React 19](https://react.dev/) with [Vite](https://vitejs.dev/)
- [axios](https://axios-http.com/) — API client
- [recharts](https://recharts.org/) — charts (pie, bar, line)

**Model** (`/model`)
- Tuned `RandomForestClassifier` (500 trees, `max_depth=20`, `min_samples_leaf=2`, `class_weight='balanced'`)
- Preprocessing: `StandardScaler` for numerics, `OneHotEncoder(handle_unknown='ignore')` for department, ordinal encoding for salary

**Analysis** (`/notebook`)
- `prediction.ipynb` — exploratory data analysis and model comparison notebook

---

## Project Structure

```
employee_exit_prediction_system/
├── README.md                 # This file
├── Report.md                 # Detailed capstone report (EDA, modeling, recommendations)
├── sample.csv                # Sample input CSV for batch prediction
├── backend/                  # FastAPI API (runs on :8000)
│   ├── main.py               # API routes + model loading
│   ├── schemas.py            # Pydantic request/response models
│   ├── db.py                 # SQLite helpers (init_db, save_prediction, get_history, ...)
│   ├── explain.py            # SHAP explainability wrapper
│   ├── requirements.txt      # Python dependencies
│   ├── predictions.db        # SQLite history database (created at runtime)
│   └── venv/                 # Python virtual environment
├── data/                     # Training data
│   └── HR_Data.csv           # ~15,000 employee records
├── frontend/                 # React + Vite SPA (runs on :5173)
│   ├── src/
│   │   ├── App.jsx           # Main app: Predict / Batch / Dashboard / History / Model Card
│   │   ├── App.css           # Styles
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js / ...  # Vite config
├── model/                    # Model training + serialized model
│   ├── train.py              # Reproducible training script
│   └── model.pkl             # Trained pipeline (RandomForest + preprocessing)
└── notebook/
    └── prediction.ipynb    # EDA and model comparison notebook
```


---

## Model Performance at a Glance

Trained on ~14,999 rows (~76% stay / ~24% leave), 80/20 stratified split.

| Metric | Value |
|---|---|
| Test ROC-AUC | **0.992** |
| Accuracy | 0.99 |
| Precision (leave) | 0.99 |
| Recall (leave) | 0.96 |
| F1-score (leave) | 0.98 |

Confusion matrix (3,000 test rows):

| | Pred. Stay | Pred. Leave |
|---|---|---|
| **Actual Stay** | 2,281 | 5 |
| **Actual Leave** | 29 | 685 |

Top 5 drivers (Random Forest feature importance):
1. `satisfaction_level` — 0.2904
2. `time_spend_company` — 0.2435
3. `average_monthly_hours` — 0.1573
4. `number_project` — 0.1473
5. `last_evaluation` — 0.1299

Together these five account for ~97% of model decisions.

> Full details, EDA, and HR recommendations are in [`Report.md`](./Report.md).

---

## Prerequisites

- **Python 3.10+** (with `pip` and `venv`)
- **Node.js 18+** and **npm** (for the frontend)
- The training data file `data/HR_Data.csv` (already included)

---

## Quick Start

### Option A: Run backend + frontend together (recommended)

Open two terminals in the project root.

**Terminal 1 — Backend:**
```powershell
cd D:\Projects\EmployeeExitPredictor\backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python main.py
```
The API starts at `http://localhost:8000` (interactive docs at `http://localhost:8000/docs`). You can also start it with hot reload using `python -m uvicorn main:app --reload --port 8000`.

**Terminal 2 — Frontend:**
```powershell
cd D:\Projects\EmployeeExitPredictor\frontend
npm install
npm run dev
```
The app starts at `http://localhost:5173` and calls the backend at `http://localhost:8000` (see `src/App.jsx`, `const API = "http://localhost:8000"`).

Open the frontend in your browser, enter employee details, and click **Predict Exit Risk**.

### Option B: Run services separately

Follow the same steps above but start each service in its own terminal. The frontend hard-codes the backend URL as `http://localhost:8000`; if you run the backend elsewhere, update `const API` in `frontend/src/App.jsx`.

---

## Backend API Reference

Base URL: `http://localhost:8000`  
Interactive docs: `http://localhost:8000/docs`

### `GET /health`
Health check. Returns `{"status": "ok"}`.

### `POST /predict`
Single-employee prediction without explanations.

**Request body:**
```json
{
  "satisfaction_level": 0.42,
  "last_evaluation": 0.78,
  "number_project": 4,
  "average_monthly_hours": 210,
  "time_spend_company": 3,
  "work_accident": 0,
  "promotion_last_5years": 0,
  "department": "sales",
  "salary": "medium"
}
```

**Response:**
```json
{
  "will_leave": 0,
  "probability": 0.1823,
  "risk_label": "Low"
}
```

### `POST /predict/explain`
Single-employee prediction **with SHAP top drivers**. Used by the frontend Predict view.

**Response:**
```json
{
  "will_leave": 0,
  "probability": 0.1823,
  "risk_label": "Low",
  "top_drivers": [
    {"feature": "satisfaction_level", "impact": -0.1234},
    {"feature": "time_spend_company", "impact": 0.0456}
  ]
}
```

### `GET /history?limit=50`
Returns recent prediction history from SQLite (newest first).

### `GET /model-info`
Returns model metadata: algorithm, hyperparameters, metrics, confusion matrix, feature importance, training data summary, and limitations. Powers the frontend Model Card view.

### `GET /analytics`
Returns aggregated analytics for the dashboard: risk distribution, predictions by department, average probability, and the last-20 probability trend.

### `POST /predict/batch`
Upload a CSV file (`multipart/form-data`, field name `file`). Required columns:

```
satisfaction_level, last_evaluation, number_project, average_monthly_hours,
time_spend_company, work_accident, promotion_last_5years, department, salary
```

**Response:**
```json
{
  "rows": 5,
  "high_risk": 1,
  "medium_risk": 2,
  "low_risk": 2,
  "csv": "satisfaction_level,...,probability,will_leave,risk_label\n..."
}
```
The frontend provides a **Download results CSV** button that saves `hr_attrition_predictions.csv`.

---

## Frontend Views

| Tab | Purpose |
|---|---|
| **Predict** | Single-employee form; shows probability, risk label, and SHAP driver bars |
| **Batch** | CSV upload; shows KPIs (rows scored, risk breakdown) and download link |
| **Dashboard** | Risk distribution pie, predictions-by-department bar, probability trend line |
| **History** | Table of past predictions pulled from `/history` |
| **Model Card** | Model metrics, feature importance chart, confusion matrix, training data, limitations |

The default form values in `frontend/src/App.jsx` match a typical employee profile and can be edited as needed.

---

## Retraining the Model

To retrain from scratch using `data/HR_Data.csv`:

```powershell
cd D:\Projects\EmployeeExitPredictor\model
python train.py
```

`train.py`:
1. Loads `../data/HR_Data.csv`
2. Cleans column names (fixes `average_montly_hours` typo), casts binary flags to int, ordinal-encodes `salary`
3. Builds a scikit-learn `Pipeline`: `ColumnTransformer` (StandardScaler + OneHotEncoder) → `RandomForestClassifier(n_estimators=500, max_depth=20, min_samples_leaf=2, class_weight='balanced')`
4. Evaluates on a stratified 80/20 test split (prints ROC-AUC + classification report)
5. Saves the fitted pipeline to `model.pkl`

The backend loads `../model/model.pkl` at startup, so restart the backend after retraining.

---

## Data Schema

**Input features (9 columns):**

| Column | Type | Description | Example |
|---|---|---|---|
| `satisfaction_level` | float (0–1) | Employee satisfaction score | 0.42 |
| `last_evaluation` | float (0–1) | Last performance evaluation | 0.78 |
| `number_project` | int (1–20) | Projects assigned | 4 |
| `average_monthly_hours` | int (50–400) | Avg monthly work hours | 210 |
| `time_spend_company` | int (1–20) | Years at company | 3 |
| `work_accident` | int (0/1) | Had a work accident | 0 |
| `promotion_last_5years` | int (0/1) | Promoted in last 5 years | 0 |
| `department` | string | Department name | `sales` |
| `salary` | string | Salary level | `low` / `medium` / `high` |

Valid departments: `sales`, `accounting`, `hr`, `technical`, `support`, `management`, `IT`, `product_mng`, `marketing`, `RandD`.

**Target:** `left` (1 = left, 0 = stayed).

See [`sample.csv`](./sample.csv) for a correctly formatted batch input example.

---

## Configuration

- **Backend URL:** Edit `const API = "http://localhost:8000"` in `frontend/src/App.jsx`.
- **Risk thresholds** (in `backend/main.py`, `_risk_label`):
  - `High` if probability ≥ 0.7
  - `Medium` if probability ≥ 0.4
  - `Low` otherwise
- **Leave/Stay cutoff:** `probability >= 0.5` (in `backend/main.py`).
- **CORS:** Currently allows all origins (`allow_origins=["*"]`); tighten for production.

---

## Project Artifacts

- [`Report.md`](./Report.md) — full capstone report: business problem, EDA (three leaver clusters, satisfaction vs hours), model comparison (Logistic Regression → Random Forest), hyperparameter tuning, test-set evaluation, feature importance, HR recommendations, and limitations.
- [`notebook/prediction.ipynb`](./notebook/prediction.ipynb) — EDA and modeling notebook.
- [`model/train.py`](./model/train.py) — reproducible training script.
- [`sample.csv`](./sample.csv) — sample batch input.

---

## Limitations

- Single-company dataset (~15,000 records); generalizability to other organizations is unknown.
- ~3,000 exact duplicate rows are retained by design (they represent distinct employees with identical attributes).
- No threshold tuning; a fixed 0.5 cutoff is used for leave/stay.
- Ensemble hyperparameters were tuned on a limited grid.
- `salary` is ordinal-encoded (`low=0, medium=1, high=2`); target encoding could be explored.
- Department and promotion are weak predictors in this dataset.

See the **Model Card** view in the frontend (or `GET /model-info`) for the full limitations list served by the API.

---

## License

MIT License. See [`Report.md`](./Report.md) for the academic capstone context of this project.
