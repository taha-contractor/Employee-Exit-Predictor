import sqlite3
from datetime import datetime
from pathlib import Path

DB = str(Path(__file__).resolve().parent / "predictions.db")

def init_db():
    conn = sqlite3.connect(DB)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            satisfaction_level REAL,
            last_evaluation REAL,
            number_project INTEGER,
            average_monthly_hours INTEGER,
            time_spend_company INTEGER,
            work_accident INTEGER,
            promotion_last_5years INTEGER,
            department TEXT,
            salary TEXT,
            probability REAL,
            will_leave INTEGER,
            risk_label TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_prediction(emp_dict, probability, will_leave, risk_label):
    conn = sqlite3.connect(DB)
    conn.execute("""
        INSERT INTO predictions (created_at, satisfaction_level, last_evaluation,
            number_project, average_monthly_hours, time_spend_company,
            work_accident, promotion_last_5years, department, salary,
            probability, will_leave, risk_label)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        datetime.utcnow().isoformat(),
        emp_dict["satisfaction_level"], emp_dict["last_evaluation"],
        emp_dict["number_project"], emp_dict["average_monthly_hours"],
        emp_dict["time_spend_company"], emp_dict["work_accident"],
        emp_dict["promotion_last_5years"], emp_dict["department"],
        emp_dict["salary"], probability, will_leave, risk_label,
    ))
    conn.commit()
    conn.close()

def get_history(limit=50):
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]

def save_predictions_bulk(rows: list[dict]):
    """rows: list of dicts with keys matching the predictions table columns
       (satisfaction_level, last_evaluation, ..., department, salary,
        probability, will_leave, risk_label)."""
    if not rows:
        return
    conn = sqlite3.connect(DB)
    conn.executemany("""
        INSERT INTO predictions (
            created_at, satisfaction_level, last_evaluation,
            number_project, average_monthly_hours, time_spend_company,
            work_accident, promotion_last_5years, department, salary,
            probability, will_leave, risk_label
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, [(
        datetime.utcnow().isoformat(),
        r["satisfaction_level"], r["last_evaluation"],
        r["number_project"], r["average_monthly_hours"],
        r["time_spend_company"], r["work_accident"],
        r["promotion_last_5years"], r["department"],
        r["salary"], r["probability"], r["will_leave"], r["risk_label"],
    ) for r in rows])
    conn.commit()
    conn.close()