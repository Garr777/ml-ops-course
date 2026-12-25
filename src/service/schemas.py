from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ContractType = Literal["month-to-month", "one_year", "two_year"]
InternetService = Literal["fiber", "dsl", "none"]
PaymentMethod = Literal["electronic_check", "mailed_check", "bank_transfer", "credit_card"]

EXAMPLE = {
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


class Customer(BaseModel):
    model_config = ConfigDict(json_schema_extra={"example": EXAMPLE})

    customer_id: str | None = Field(
        None, min_length=1, max_length=64, description="Не признак: нужен для канареечного выката"
    )
    tenure_months: int = Field(..., ge=0, le=200, description="Стаж клиента в месяцах")
    monthly_charges: float = Field(..., ge=0, le=1000, description="Тариф, руб./мес")
    total_charges: float | None = Field(None, ge=0, description="Списано за всё время, руб.")
    contract_type: ContractType
    internet_service: InternetService
    payment_method: PaymentMethod
    num_support_calls: int = Field(..., ge=0, le=100, description="Обращения в поддержку")
    has_tech_support: int = Field(..., ge=0, le=1)
    is_senior: int = Field(..., ge=0, le=1)
    avg_monthly_gb: float = Field(..., ge=0, le=5000, description="Трафик, ГБ/мес")


class BatchRequest(BaseModel):
    items: list[Customer] = Field(..., min_length=1, max_length=1000)


class ModelResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_version: str


class ReloadRequest(BaseModel):
    canary_share: float | None = Field(None, ge=0, le=1)


class Prediction(ModelResponse):
    churn_probability: float
    churn: int
    threshold: float


class BatchPrediction(BaseModel):
    items: list[Prediction]
    count: int


class Contribution(BaseModel):
    feature: str
    contribution: float


class Explanation(ModelResponse):
    churn_probability: float
    method: Literal["linear_contribution", "global_importance"]
    note: str
    top_features: list[Contribution]


class HealthResponse(ModelResponse):
    status: Literal["ok", "degraded"]
    model_loaded: bool


class ReloadResponse(ModelResponse):
    previous_version: str
    details: dict
