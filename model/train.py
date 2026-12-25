"""
Reproducible training script for the HR Attrition model.
Run from the model/ directory:  python train.py
Outputs:  model/model.pkl
"""
from pathlib import Path
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR.parent / "data" / "HR_Data.csv"
OUT_PATH = BASE_DIR / "model.pkl"


def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.rename(columns={"average_montly_hours": "average_monthly_hours"})
    df["department"] = df["department"].str.strip()
    for c in ["work_accident", "left", "promotion_last_5years"]:
        df[c] = df[c].astype(int)
    df["salary"] = df["salary"].map({"low": 0, "medium": 1, "high": 2})
    return df


def build_pipeline() -> Pipeline:
    num_cols = [
        "satisfaction_level", "last_evaluation", "number_project",
        "average_monthly_hours", "time_spend_company",
        "work_accident", "promotion_last_5years",
    ]
    cat_cols = ["department"]

    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline([("pre", pre), ("clf", clf)])


def main():
    df = load_and_clean(DATA_PATH)
    X = df.drop(columns=["left"])
    y = df["left"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipe = build_pipeline()
    pipe.fit(X_train, y_train)

    y_prob = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    print("Test ROC-AUC:", round(roc_auc_score(y_test, y_prob), 4))
    print(classification_report(y_test, y_pred))

    joblib.dump(pipe, OUT_PATH)
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()