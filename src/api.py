from contextlib import asynccontextmanager
from datetime import datetime
from typing import Generator

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from src.config import settings
from src.database import RetentionLog, SessionLocal, init_db, is_in_cooldown
from src.explainer import predict_and_explain
from src.notifier import dispatch_retention_in_background


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="ChurnAction API",
    description="Predição calibrada de churn com explicabilidade SHAP e disparo automatizado de retenção.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class CustomerPayload(BaseModel):
    customer_id: str = Field(..., examples=["CUST-9042"])
    customer_name: str = Field(default="Cliente", examples=["Carlos Silva"])
    tenure: int = Field(..., ge=0, examples=[2])
    MonthlyCharges: float = Field(..., gt=0, examples=[98.50])
    TotalCharges: float = Field(..., ge=0, examples=[197.00])
    Contract: str = Field(..., examples=["Month-to-month"])
    InternetService: str = Field(..., examples=["Fiber optic"])
    OnlineSecurity: str = Field(..., examples=["No"])
    TechSupport: str = Field(..., examples=["No"])
    PaymentMethod: str = Field(..., examples=["Electronic check"])
    PaperlessBilling: str = Field(..., examples=["Yes"])
    Partner: str = Field(..., examples=["No"])
    Dependents: str = Field(..., examples=["No"])

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "customer_id": "CUST-9042",
                "customer_name": "Carlos Silva",
                "tenure": 2,
                "MonthlyCharges": 98.50,
                "TotalCharges": 197.00,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaymentMethod": "Electronic check",
                "PaperlessBilling": "Yes",
                "Partner": "No",
                "Dependents": "No",
            }
        }
    )


class FactorItem(BaseModel):
    feature: str
    shap_impact: float


class PredictionResponse(BaseModel):
    customer_id: str
    customer_name: str
    churn_probability: float
    threshold: float
    action_status: str
    in_cooldown: bool
    top_risk_feature: str
    top_risk_label: str
    top_3_factors: list[FactorItem]
    retention_message: str


class RetentionLogSchema(BaseModel):
    id: int
    customer_id: str
    churn_probability: float
    top_risk_factor: str | None
    message_sent: bool
    message_content: str | None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "churn_threshold": settings.churn_threshold,
        "cooldown_days": settings.cooldown_days,
        "telegram_enabled": settings.enable_notifications,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(
    customer: CustomerPayload,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    try:
        result = predict_and_explain(customer.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    should_trigger = result["trigger_action"]
    cooldown_active = is_in_cooldown(db, customer.customer_id)

    if should_trigger and not cooldown_active:
        action_status = "DISPATCH_SCHEDULED"
    elif should_trigger and cooldown_active:
        action_status = "SKIPPED_COOLDOWN"
    else:
        action_status = "NO_ACTION_BELOW_THRESHOLD"

    log_entry = RetentionLog(
        customer_id=customer.customer_id,
        churn_probability=result["churn_probability"],
        top_risk_factor=result["top_risk_label"],
        message_sent=False,
        message_content=result["retention_message"] if should_trigger else None,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    if action_status == "DISPATCH_SCHEDULED":
        notification_payload = {
            "customer_id": customer.customer_id,
            "customer_name": customer.customer_name,
            **result,
        }
        background_tasks.add_task(
            dispatch_retention_in_background,
            log_id=log_entry.id,
            payload=notification_payload,
        )

    return PredictionResponse(
        customer_id=customer.customer_id,
        customer_name=customer.customer_name,
        churn_probability=result["churn_probability"],
        threshold=result["threshold"],
        action_status=action_status,
        in_cooldown=cooldown_active,
        top_risk_feature=result["top_risk_feature"],
        top_risk_label=result["top_risk_label"],
        top_3_factors=result["top_3_factors"],
        retention_message=result["retention_message"],
    )


@app.get("/history", response_model=list[RetentionLogSchema])
def get_retention_history(limit: int = 50, db: Session = Depends(get_db)):
    """Lista os últimos registros de predição e disparos realizados."""
    return (
        db.query(RetentionLog)
        .order_by(RetentionLog.created_at.desc())
        .limit(limit)
        .all()
    )


@app.delete("/cooldown/{customer_id}")
def reset_customer_cooldown(customer_id: str, db: Session = Depends(get_db)):
    """Remove o bloqueio de cooldown de um cliente para facilitar testes e demonstrações."""
    updated = (
        db.query(RetentionLog)
        .filter(
            RetentionLog.customer_id == customer_id,
            RetentionLog.message_sent.is_(True),
        )
        .update({"message_sent": False})
    )
    db.commit()
    return {"customer_id": customer_id, "records_reset": updated}