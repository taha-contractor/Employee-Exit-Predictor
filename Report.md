# Capstone Project: Employee Exit Predictor — Full-Stack Machine Learning System

> 📖 **For setup, installation, API reference, and usage instructions, see [README.md](./README.md). This report focuses on the analytical methodology, EDA, model comparison, and HR recommendations.**

## 1. Executive Summary

This project addresses the business problem of premature employee attrition using Machine Learning and a production-style full-stack architecture. Using a dataset of ~15,000 employee records, multiple classification models were trained and compared. A tuned **Random Forest ensemble** achieved a **Test ROC-AUC of 0.992**, **99% precision**, **96% recall**, and **0.98 F1-score** for predicting employee exits. The model was wrapped in an end-to-end local web platform featuring per-prediction SHAP explainability, batch CSV scoring, SQLite prediction history, an interactive analytics dashboard, and a comprehensive in-app model card.

---

## 2. Business Problem & Objectives

When an employee quits an organization, they take away experience, skills, and knowledge acquired over time. This affects the organization not only through lost productivity but also through the cost and time required to find and train a suitable replacement. The HR department of a multinational company wants to understand the reasons for premature exits of experienced employees using Machine Learning techniques.

**Objectives:**
1. Explore the dataset and determine if it can be used as-is.
2. Determine the relationship between satisfaction level and working hours of employees who have left.
3. Understand the effect of satisfaction level, department, promotion in last 5 years, and salary level on leavers.
4. Build and tune a machine learning model to predict employee exit.
5. Deploy the model as an interactive full-stack application with explainability and analytics.

---

## 3. Dataset Description

The dataset contains 14,999 records with 10 columns:

| Column | Description |
|---|---|
| `satisfaction_level` | Employee satisfaction level (0–1) |
| `last_evaluation` | Last evaluation score (0–1) |
| `number_project` | Number of projects assigned |
| `average_montly_hours` | Average monthly working hours |
| `time_spend_company` | Years spent at the company |
| `Work_accident` | Whether the employee had a work accident (0/1) |
| `left` | Target variable — whether the employee left (1) or stayed (0) |
| `promotion_last_5years` | Whether promoted in the last 5 years (0/1) |
| `Department` | Department name (10 categories) |
| `salary` | Salary level (`low` / `medium` / `high`) |

---

## 4. Data Exploration & Cleaning

### 4.1 Data Quality Checks

- **Missing values:** None found across all 10 columns.
- **Duplicate rows:** ~3,000 exact duplicates present in the dataset. **Retained by design** — they represent distinct employees with identical attributes; dropping them would bias the sample.
- **Data types:** Numeric features correctly typed; binary flags (`work_accident`, `left`, `promotion_last_5years`) cast to integer.
- **Column name typo:** `average_montly_hours` renamed to `average_monthly_hours`.
- **Class balance:** ~76% stayed / 24% left — imbalanced. Addressed via `class_weight='balanced'`, stratified train/test split, and reporting precision/recall/F1 instead of accuracy.

### 4.2 Encoding Decisions

- `salary` → ordinal encoding: `low=0, medium=1, high=2`.
- `department` → one-hot encoding (10 levels) with `handle_unknown='ignore'`.
- Binary flags → integer (`0`/`1`).

**Verdict:** The dataset is fully usable after the above cleaning and encoding steps.

---

## 5. Exploratory Data Analysis (EDA)

### 5.1 Satisfaction Level vs. Working Hours (Leavers Only)

The relationship between satisfaction and hours among leavers is **non-linear** (Pearson correlation ≈ −0.1). A scatter plot reveals **three distinct clusters**:

1. **Burned-out employees:** low satisfaction (~0.1), high hours (~250–310).
2. **Disengaged / underutilized employees:** low satisfaction (~0.4), low hours (~130–160).
3. **High-performing leavers:** high satisfaction (~0.8), medium-high hours (~220–280).

A simple linear correlation is misleading; the relationship must be interpreted by segment.

### 5.2 Effect of Satisfaction, Department, Promotion, and Salary

| Factor | Finding |
|---|---|
| **Satisfaction** | Strongest signal. Leavers are bimodal — a large mass at very low satisfaction (<0.2) and a second mass at high satisfaction (~0.7–0.9). |
| **Salary** | Attrition decreases monotonically: low ≈ 29%, medium ≈ 20%, high ≈ 7%. |
| **Promotion (last 5 years)** | Strong protective factor: not promoted ≈ 24% exit vs promoted ≈ 2–5% (only ~2% were promoted). |
| **Department** | Weak effect: attrition rates cluster around 22–26% across all departments. |

---

## 6. Preprocessing Pipeline

- **Features (`X`):** all columns except `left`.
- **Target (`y`):** `left`.
- **Numeric features:** standardized with `StandardScaler`.
- **Department:** one-hot encoded with `OneHotEncoder(handle_unknown='ignore')`.
- **Salary:** ordinal encoded prior to pipeline (`low=0, medium=1, high=2`).
- **Train/test split:** 80/20, stratified on `left`, `random_state=42`.
- **Cross-validation:** 5-fold StratifiedKFold, `shuffle=True`, `random_state=42`.

---

## 7. Model Building & Comparison

### 7.1 Baseline & Ensemble Models (5-Fold Stratified CV, ROC-AUC)

| Model | CV ROC-AUC |
|---|---|
| Logistic Regression | 0.817 ± 0.006 |
| Naive Bayes | 0.803 ± 0.007 |
| KNN (`k=15`) | 0.975 ± 0.004 |
| Decision Tree | 0.977 ± 0.003 |
| SVM (RBF) | 0.977 ± 0.004 |
| Gradient Boosting | 0.988 ± 0.004 |
| Extra Trees | 0.991 ± 0.003 |
| **Random Forest** | **0.992 ± 0.003** |

**Observations:**
- Ensemble methods consistently outperform single-model baselines.
- Random Forest achieves the highest CV ROC-AUC (0.992).
- Logistic Regression and Naive Bayes lag substantially — confirming a highly non-linear decision boundary consistent with the three clusters found in EDA.

### 7.2 Hyperparameter Tuning — Decision Tree (Interpretable Baseline)

Grid search over `max_depth`, `min_samples_leaf`, and `criterion`:

- **Best parameters:** `criterion='gini'`, `max_depth=None`, `min_samples_leaf=8`
- **Best CV ROC-AUC:** 0.983

### 7.3 Hyperparameter Tuning — Random Forest (Final Model)

Grid search over `n_estimators`, `max_depth`, and `min_samples_leaf`:

- **Best parameters:** `n_estimators=500`, `max_depth=20`, `min_samples_leaf=2`
- **Best CV ROC-AUC:** 0.992

The tuned Random Forest matches the untuned ensemble's CV score, indicating stability and low sensitivity to these hyperparameters.

### 7.4 Final Model Selection

**Tuned Random Forest** selected as the production model because:
- Highest CV ROC-AUC (0.992) and highest Test ROC-AUC (0.992).
- Dramatically reduces false alarms compared to the Decision Tree (5 vs 104).
- Retains high recall for leavers (0.96).
- Provides feature importances for interpretation.

The tuned **Decision Tree** is retained as an interpretable baseline.

---

## 8. Test-Set Evaluation

### 8.1 Tuned Decision Tree (Baseline)

| Metric | Value |
|---|---|
| Test ROC-AUC | 0.985 |
| Accuracy | 0.96 |
| Precision (left=1) | 0.87 |
| Recall (left=1) | 0.96 |
| F1-score (left=1) | 0.91 |

Confusion matrix (3,000 test rows):

| | Predicted Stay (0) | Predicted Leave (1) |
|---|---|---|
| **Actual Stay (0)** | 2,182 | 104 |
| **Actual Leave (1)** | 25 | 689 |

### 8.2 Tuned Random Forest (Final Model)

| Metric | Value |
|---|---|
| **Test ROC-AUC** | **0.992** |
| Accuracy | 0.99 |
| Precision (left=1) | 0.99 |
| Recall (left=1) | 0.96 |
| F1-score (left=1) | 0.98 |

Confusion matrix (3,000 test rows):

| | Predicted Stay (0) | Predicted Leave (1) |
|---|---|---|
| **Actual Stay (0)** | 2,281 | 5 |
| **Actual Leave (1)** | 29 | 685 |

### 8.3 Model Comparison

| Metric | Tuned DT | Tuned RF |
|---|---|---|
| Test ROC-AUC | 0.985 | **0.992** |
| Precision (left) | 0.87 | **0.99** |
| Recall (left) | 0.96 | 0.96 |
| F1 (left) | 0.91 | **0.98** |
| False alarms | 104 | **5** |
| Missed leavers | 25 | 29 |

**Interpretation:** Random Forest cuts false alarms from 104 to 5 (precision jumps 0.87 → 0.99) while maintaining recall at 0.96. Test ROC-AUC matches CV (0.992) — no overfitting.

---

## 9. Feature Importance

### 9.1 Random Forest (Final Model)

| Feature | Importance |
|---|---|
| `satisfaction_level` | **0.2904** |
| `time_spend_company` | **0.2435** |
| `average_monthly_hours` | **0.1573** |
| `number_project` | **0.1473** |
| `last_evaluation` | **0.1299** |
| `work_accident` | 0.0113 |
| `department_technical` | 0.0038 |
| `department_sales` | 0.0033 |
| `department_support` | 0.0025 |
| `promotion_last_5years` | 0.0021 |

### 9.2 Key Insight

In the Random Forest, importance is distributed across the top five drivers: `satisfaction_level` (29%), `time_spend_company` (24%), `average_monthly_hours` (16%), `number_project` (15%), and `last_evaluation` (13%) together account for **~97%** of the model's decisions. The ensemble captures workload and evaluation effects that the single tree underweights. Department and promotion remain negligible predictors.

---

## 10. Full-Stack System Architecture & Enhancements

To make the solution portfolio-grade, the model was wrapped in a full-stack ML platform with a React + Vite frontend, FastAPI backend, SQLite persistence, SHAP explainability, and batch processing.

### 10.1 Architecture

```text
React + Vite + Recharts (Frontend)
        │  axios HTTP
        ▼
FastAPI + Pydantic (Backend)
        │  joblib + SHAP
        ▼
model.pkl (Tuned Random Forest Pipeline) + SQLite (predictions.db)
```

### 10.2 Backend Endpoints (Local FastAPI Server)

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service health check (`{"status": "ok"}`) |
| `/predict` | POST | Single employee prediction; saves result to SQLite |
| `/predict/explain` | POST | Prediction + top-8 SHAP local feature drivers; saves result to SQLite |
| `/predict/batch` | POST | Accepts CSV upload, scores all rows, bulk-saves to SQLite, returns summary KPIs + downloadable scored CSV |
| `/history` | GET | Returns the last `limit` (default 50) predictions from SQLite |
| `/analytics` | GET | Returns dashboard aggregates: total predictions, risk distribution, counts by department, average probability, and last-20 probability trend |
| `/model-info` | GET | Returns model card JSON: algorithm, hyperparameters, test metrics, confusion matrix, feature importances, training data summary, limitations |

### 10.3 Frontend Tabs (React + Vite + Recharts)

1. **Predict:**
   - Input form for all 9 employee features (number inputs, dropdowns for department/salary, checkboxes for binary flags).
   - Calls `/predict/explain` (falls back to `/predict` if explain fails).
   - Displays a color-coded result card (Prediction: Will Leave / Will Stay, Probability %, Risk Level: Low / Medium / High).
   - Renders **"Why this prediction (SHAP)"** horizontal bars showing the top 8 drivers: red bars for positive impact (increases exit risk), green bars for negative impact (decreases risk).

2. **Batch:**
   - CSV file uploader with dashed border and gradient file-selector button.
   - Calls `/predict/batch`; on success, shows 4 KPI cards (rows scored, high risk, medium risk, low risk) and a **"Download results CSV"** button that triggers a client-side download of the scored CSV.
   - All batch rows are persisted to SQLite so they appear in History and Dashboard.

3. **Dashboard:**
   - 3 KPI cards: Total predictions, Avg exit probability, High-risk count.
   - **Pie chart** (Recharts) of risk distribution (Low/Medium/High).
   - **Bar chart** of predictions grouped by department.
   - **Line chart** of exit probability trend over the last 20 predictions.
   - Empty state message if no predictions exist yet.

4. **History:**
   - Table displaying the most recent predictions from SQLite: Time, Satisfaction, Hours, Tenure, Department, Salary, Probability, Risk.
   - Empty state message if no predictions exist yet.

5. **Model Card:**
   - **Header banner:** "Production Model" badge, model name (`RandomForestClassifier (tuned)`), algorithm description, and a highlighted Test ROC-AUC panel (`0.992`).
   - **Metric cards (5):** CV ROC-AUC, Precision, Recall, F1 Score, Accuracy — hoverable with accent border.
   - **Feature Importance chart:** Full-width vertical `BarChart` with all 10 features shown (`interval={0}`, `height={420}`, `width={170}` on YAxis), gradient blue-to-purple bars, subtle hover row highlight (`cursor={{ fill: "rgba(91,140,255,0.12)" }}`), and brighter active bar.
   - **Confusion Matrix (2×2 grid):** Properly labeled rows (Actual Stay / Actual Leave) and columns (Pred Stay / Pred Leave), color-coded cells (TN blue, FP amber, FN red, TP green), and a summary note ("Only 29 leavers missed out of 714; only 5 false alarms out of 2,286 stayers").
   - **Training Data panel:** Source (`HR_Data.csv`), rows (14,999), features (9), target (`left`), class balance (76% stay / 24% leave).
   - **Limitations panel:** Bulleted list of model caveats.

### 10.4 SHAP Explainability

- Implemented `backend/explain.py` using `shap.TreeExplainer` on the Random Forest classifier inside the saved pipeline.
- SHAP output layouts vary across versions (list `[class0, class1]`, 2D array, or 3D array). The normalizer inspects `ndim` and shape to extract the class-1 row into a 1-D vector of length `n_features`, flattens it, cleans NaN/inf, and truncates to match `feature_names_out`.
- Returns the top 8 features sorted by absolute SHAP value as `{feature, impact}` objects.
- Frontend renders these as signed horizontal bars; positive impact (red gradient) pushes toward exit, negative impact (green gradient) pushes toward retention.

### 10.5 SQLite Persistence

- `backend/db.py` initializes `predictions.db` at startup with a `predictions` table (id, created_at, 9 input features, probability, will_leave, risk_label).
- `save_prediction()` inserts a single row (used by `/predict` and `/predict/explain`).
- `save_predictions_bulk()` uses `executemany` to insert all rows from `/predict/batch` in one transaction.
- `get_history(limit=50)` returns rows ordered newest-first as dicts; this feeds both the `/history` endpoint and the `/analytics` aggregation endpoint.

### 10.6 Reproducible Training Script

- Created `model/train.py` to regenerate `model/model.pkl` from `data/HR_Data.csv`:
  - Renames `average_montly_hours` → `average_monthly_hours`, strips whitespace, casts binary flags, maps `salary` to ordinal.
  - Builds the same `ColumnTransformer` + `RandomForestClassifier(n_estimators=500, max_depth=20, min_samples_leaf=2, class_weight='balanced', random_state=42)` pipeline.
  - Runs an 80/20 stratified split, fits, prints Test ROC-AUC + classification report, and saves `model.pkl` via `joblib`.
- Ensures anyone can clone the repo and reproduce the exact production model with `python train.py`.

---

## 11. Conclusions

1. **Data usability:** The dataset is usable after renaming the misspelled column, ordinal-encoding `salary`, one-hot-encoding `department`, and casting binary flags. Duplicate rows are retained by design; class imbalance is handled via `class_weight='balanced'` and stratified splitting.
2. **Satisfaction vs. hours (leavers):** Non-linear relationship with three distinct clusters — burned-out, disengaged, and high-performing leavers.
3. **Group effects:** Satisfaction is the strongest signal; salary and promotion matter; department barely matters.
4. **Model performance:** Ensemble methods outperform single-model baselines. The **tuned Random Forest** achieves **Test ROC-AUC = 0.992**, **Precision 0.99**, **Recall 0.96**, and **F1 0.98** for leavers — a substantial improvement over the tuned Decision Tree (Test AUC 0.985, Precision 0.87).
5. **Key drivers:** `satisfaction_level`, `time_spend_company`, `average_monthly_hours`, `number_project`, and `last_evaluation` together account for ~97% of the model's decisions.
6. **Application value:** The full-stack app turns the model into an operational HR tool with per-case SHAP explanations, batch scoring, persistent history, dashboard analytics, and an in-app model card.

---

## 12. HR Recommendations

1. **Two intervention groups:**
   - *Low-satisfaction employees* (especially low-salary, unpromoted, low-hour/2-project staff) → engagement and role-clarity review.
   - *High-satisfaction, high-hour employees* → workload relief and retention conversations (high performers at burnout risk).
2. **Tenure risk window:** Target retention efforts at employees approaching common exit tenure milestones (3 and 5–6 years).
3. **Promotion visibility:** Ensure career-path conversations for long-tenured staff without recent promotions.
4. **Deploy the tuned Random Forest as an early-warning scorer:** 96% recall means HR can flag at-risk employees with very few missed leavers; 99% precision means almost no false alarms.
5. **Use SHAP / Decision Tree for explainability:** When HR needs to understand *why* an employee was flagged, the SHAP local drivers and tree splits provide transparent rationale.

---

## 13. Limitations & Future Work

A concise summary of limitations is provided in [README.md → Limitations](./README.md#limitations). The items below expand on those with additional future-work directions specific to this capstone.

- Duplicate rows retained by design; results may shift slightly if deduplicated.
- `salary` was ordinal-encoded; target encoding could be explored.
- Ensemble hyperparameters tuned on a limited grid; wider search could yield further small gains.
- Stacking or voting classifiers (combining Decision Tree + SVM + Logistic Regression) were not evaluated and are a natural extension.
- Threshold tuning (e.g., lowering the decision threshold) could raise recall further at the cost of precision, depending on HR's cost trade-off.
- SHAP explanations currently apply to single predictions; batch predictions could be extended with aggregated SHAP summaries.
- The dataset is from a single company; generalizability to other organizations is unknown.
- Future production hardening (not implemented in this phase): JWT authentication on history, rate limiting, model drift monitoring, Docker containerization, CI/CD, and cloud deployment.

---

## 14. Project Structure

The full project layout is documented in [README.md → Project Structure](./README.md#project-structure).

Key local paths:
- `data/HR_Data.csv` — training dataset (~15,000 records)
- `model/train.py` — reproducible training script
- `model/model.pkl` — serialized tuned Random Forest pipeline
- `backend/` — FastAPI API (runs on `:8000`)
- `frontend/` — React + Vite SPA (runs on `:5173`)
- `notebook/prediction.ipynb` — EDA and model comparison notebook

## 15. How to Run Locally

Installation, backend/frontend startup, and model reproduction steps are documented in [README.md → Quick Start](./README.md#quick-start).

Prerequisites: Python 3.10+ and Node.js 18+ with npm.

Backend: `cd backend && python -m venv venv && .\venv\Scripts\Activate.ps1 && pip install -r requirements.txt && python main.py` (Windows) — API at `http://localhost:8000`.

Frontend: `cd frontend && npm install && npm run dev` — App at `http://localhost:5173`.

Model: `cd model && python train.py` — regenerates `model/model.pkl` from `data/HR_Data.csv`.