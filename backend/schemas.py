from pydantic import BaseModel, Field
from typing import Literal

Department = Literal[
    "sales", "accounting", "hr", "technical", "support",
    "management", "IT", "product_mng", "marketing", "RandD",
]

class EmployeeInput(BaseModel):
    satisfaction_level: float = Field(..., ge=0, le=1)
    last_evaluation: float = Field(..., ge=0, le=1)
    number_project: int = Field(..., ge=1, le=20)
    average_monthly_hours: int = Field(..., ge=50, le=400)
    time_spend_company: int = Field(..., ge=1, le=20)
    work_accident: int = Field(..., ge=0, le=1)
    promotion_last_5years: int = Field(..., ge=0, le=1)
    department: Department
    salary: Literal["low", "medium", "high"]

class PredictionOutput(BaseModel):
    will_leave: int
    probability: float
    risk_label: str