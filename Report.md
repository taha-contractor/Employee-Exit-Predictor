# Capstone Project: Employee Exit Prediction Using Machine Learning

## 1. Business Problem

When an employee quits an organization, they take away experience, skills, and knowledge acquired over time. This affects the organization not only through lost productivity but also through the cost and time required to find and train a suitable replacement. The HR department of a multinational company wants to understand the reasons for premature exits of experienced employees using Machine Learning techniques.

**Objectives:**
1. Explore the dataset and check if the data can be used as-is.
2. Determine the relationship between satisfaction level and working hours of employees who have left.
3. Understand the effect of satisfaction level, department, promotion in last 5 years, and salary level on leavers.
4. Build a machine learning model to predict employee exit.

---

## 2. Dataset Description

The dataset contains ~15,000 records with 10 columns:

| Column | Description |
|---|---|
| `satisfaction_level` | Employee satisfaction level (0–1) |
| `last_evaluation` | Last evaluation score (0–1) |
| `number_project` | Number of projects assigned |
| `average_montly_hours` | Average monthly working hours |
| `time_spend_company` | Years spent at the company |
| `Work_accident` | Whether the employee had a work accident |
| `left` | Target variable — whether the employee left (1) or stayed (0) |
| `promotion_last_5years` | Whether promoted in the last 5 years |
| `Department` | Department name |
| `salary` | Salary level (low / medium / high) |

---

## 3. Data Exploration & Cleaning

### 3.1 Checks Performed

- **Missing values:** None found.
- **Duplicate rows:** ~3,000 exact duplicates present in the full dataset. **Retained** — they represent distinct employees with identical attributes; dropping them would bias the sample.
- **Data types:** Numeric features are correctly typed; binary flags (`work_accident`, `left`, `promotion_last_5years`) cast to int.
- **Column name typo:** `average_montly_hours` → renamed to `average_monthly_hours`.
- **Class balance:** ~76% stayed / 24% left — imbalanced. Handled via `class_weight='balanced'`, stratified train/test split, and reporting precision/recall/F1 instead of accuracy.

### 3.2 Encoding Decisions

- `salary` → ordinal encoding: `low=0, medium=1, high=2`.
- `department` → one-hot encoding (10 levels).
- Binary flags → integer.

**Verdict:** The dataset is usable after the above cleaning steps.

---

## 4. Exploratory Data Analysis

### 4.1 Satisfaction Level vs. Working Hours (Leavers Only)

The relationship is **non-linear** (Pearson correlation ≈ −0.1). The scatter plot reveals **three distinct clusters** among leavers:

1. **Burned-out employees:** low satisfaction (~0.1), high hours (~250–310).
2. **Disengaged / underutilized employees:** low satisfaction (~0.4), low hours (~130–160).
3. **High-performing leavers:** high satisfaction (~0.8), medium-high hours (~220–280).

A plain linear correlation is misleading here; the relationship must be interpreted by segment.

### 4.2 Effect of Satisfaction, Department, Promotion, and Salary

| Factor | Finding |
|---|---|
| **Satisfaction** | Strongest signal. Leavers are bimodal — a large mass at very low satisfaction (<0.2) and a second mass at high satisfaction (~0.7–0.9). |
| **Salary** | Attrition decreases monotonically: low ≈ 29%, medium ≈ 20%, high ≈ 7%. |
| **Promotion (last 5 years)** | Strong protective factor: not promoted ≈ 24% exit vs promoted ≈ 2–5% (only ~2% were promoted). |
| **Department** | Weak effect: attrition rates cluster around 22–26% across all departments. |

---

## 5. Preprocessing Pipeline

- Features (`X`): all columns except `left`.
- Target (`y`): `left`.
- Numeric features standardized with `StandardScaler`.
- `department` one-hot encoded with `OneHotEncoder(handle_unknown='ignore')`.
- `salary` already ordinal-encoded.
- Train/test split: 80/20, **stratified** on `left`, `random_state=42`.

---

## 6. Model Building & Comparison

### 6.1 Baseline & Ensemble Models (5-fold Stratified CV, ROC-AUC)

| Model | CV ROC-AUC |
|---|---|
| Logistic Regression | 0.817 ± 0.006 |
| Naive Bayes | 0.803 ± 0.007 |
| KNN (k=15) | 0.975 ± 0.004 |
| Decision Tree | 0.977 ± 0.003 |
| SVM (RBF) | 0.977 ± 0.004 |
| Gradient Boosting | 0.988 ± 0.004 |
| Extra Trees | 0.991 ± 0.003 |
| **Random Forest** | **0.992 ± 0.003** |

**Observations:**
- Ensemble methods (Random Forest, Extra Trees, Gradient Boosting) consistently outperform single-model baselines.
- Random Forest achieves the highest CV ROC-AUC (0.992), with Extra Trees (0.991) and Gradient Boosting (0.988) close behind.
- Logistic Regression and Naive Bayes lag substantially — confirming the decision boundary is highly non-linear (consistent with the three clusters found in EDA).

### 6.2 Hyperparameter Tuning — Decision Tree (Interpretable Baseline)

Grid search over `max_depth`, `min_samples_leaf`, and `criterion`:

**Best parameters:** `criterion='gini'`, `max_depth=None`, `min_samples_leaf=8`
**Best CV ROC-AUC: 0.983**

### 6.3 Hyperparameter Tuning — Random Forest (Final Model)

Grid search over `n_estimators`, `max_depth`, and `min_samples_leaf`:

**Best parameters:** `n_estimators=500`, `max_depth=20`, `min_samples_leaf=2`
**Best CV ROC-AUC: 0.992**

The tuned Random Forest matches the untuned ensemble's CV score, indicating the model is stable and not sensitive to these hyperparameters.

### 6.4 Final Model Selection

**Tuned Random Forest** was selected as the final production model because:
- Highest CV ROC-AUC (0.992) and highest test ROC-AUC (0.992).
- Dramatically reduces false alarms compared to the Decision Tree (5 vs 104).
- Retains high recall for leavers (0.96).
- Provides feature importances for interpretation.

The tuned **Decision Tree** is retained as an interpretable baseline/fallback.

---

## 7. Test-Set Evaluation

### 7.1 Tuned Decision Tree (Interpretable Baseline)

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

### 7.2 Tuned Random Forest (Final Model)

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

### 7.3 Model Comparison

| Metric | Tuned DT | Tuned RF |
|---|---|---|
| Test ROC-AUC | 0.985 | **0.992** |
| Precision (left) | 0.87 | **0.99** |
| Recall (left) | 0.96 | 0.96 |
| F1 (left) | 0.91 | **0.98** |
| False alarms | 104 | **5** |
| Missed leavers | 25 | 29 |

**Interpretation:**
- Random Forest cuts false alarms from 104 to 5 (precision jumps 0.87 → 0.99) while maintaining recall at 0.96.
- The model catches 685 of 714 leavers, missing only 29.
- Test ROC-AUC (0.992) matches CV (0.992) — no overfitting.
- Given the 76/24 class imbalance, precision/recall/F1 are the appropriate metrics rather than accuracy.

---

## 8. Feature Importance

### 8.1 Random Forest (Final Model)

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

### 8.2 Decision Tree (Interpretable Baseline)

| Feature | Importance |
|---|---|
| `satisfaction_level` | 0.4517 |
| `time_spend_company` | 0.3579 |
| `last_evaluation` | 0.1101 |
| `average_monthly_hours` | 0.0536 |
| `number_project` | 0.0199 |

### 8.3 Key Insight

In the Random Forest, importance is more evenly distributed across the top five drivers: `satisfaction_level` (29%), `time_spend_company` (24%), `average_monthly_hours` (16%), `number_project` (15%), and `last_evaluation` (13%) together account for **~97%** of the model's decisions. The ensemble captures workload and evaluation effects that the single tree underweights. Department and promotion remain negligible predictors.

---

## 9. Conclusions

1. **Data usability:** The dataset is usable after renaming the misspelled column, ordinal-encoding `salary`, one-hot-encoding `department`, and casting binary flags. Duplicates are retained; class imbalance is handled.
2. **Satisfaction vs. hours (leavers):** Non-linear relationship with three clusters — burned-out, disengaged, and high-performing leavers.
3. **Group effects:** Satisfaction is the strongest signal; salary and promotion matter; department barely matters.
4. **Models:** Ensemble methods outperform single-model baselines. The **tuned Random Forest** achieves **test ROC-AUC = 0.992** with **precision 0.99** and **recall 0.96** for leavers — a substantial improvement over the tuned Decision Tree (AUC 0.985, precision 0.87).
5. **Drivers:** Satisfaction level and tenure dominate, followed by workload (hours and projects) and last evaluation. This holds across both single-tree and ensemble models.

---

## 10. HR Recommendations

1. **Two intervention groups:**
   - *Low-satisfaction employees* (especially low-salary, unpromoted, low-hour/2-project staff) → engagement and role-clarity review.
   - *High-satisfaction, high-hour employees* → workload relief and retention conversations (high performers at burnout risk).
2. **Tenure risk window:** Target retention efforts at employees approaching common exit tenure milestones (3 and 5–6 years in this data).
3. **Promotion visibility:** Ensure career-path conversations for long-tenured staff without recent promotions.
4. **Deploy the tuned Random Forest as an early-warning scorer:** 96% recall means HR can flag at-risk employees with very few missed leavers; the 0.99 precision means almost no false alarms.
5. **Use the Decision Tree for explainability:** When HR needs to understand *why* an employee was flagged, the tree's top splits (satisfaction, tenure) give a transparent rationale.

---

## 11. Limitations & Future Work

- Duplicate rows retained by design; results may shift slightly if deduplicated.
- `salary` was ordinal-encoded; target encoding could be explored.
- Ensemble hyperparameters were tuned on a limited grid; wider search could yield further small gains.
- Stacking or voting classifiers (combining Decision Tree + SVM + Logistic Regression) were not evaluated and are a natural extension.
- Threshold tuning (e.g., lowering the decision threshold) could raise recall further at the cost of precision, depending on HR's cost trade-off.
- Model explainability for the ensemble could be improved with SHAP values.
- The dataset is from a single company; generalizability to other organizations is unknown.