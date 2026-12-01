from datetime import datetime, timedelta, timezone
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from src.config import settings

engine = create_engine(
    settings.database_url,
    connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class RetentionLog(Base):
    __tablename__ = "retention_logs"

    id = Column(Integer, primary_key=True, index=True)
    customer_id = Column(String, index=True, nullable=False)
    churn_probability = Column(Float, nullable=False)
    top_risk_factor = Column(String, nullable=True)
    message_sent = Column(Boolean, default=False)
    message_content = Column(String, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def init_db() -> None:
    Base.metadata.create_all(bind=engine)


def is_in_cooldown(db, customer_id: str) -> bool:
    """Verifica se o cliente já recebeu uma mensagem de retenção dentro da janela de cooldown."""
    cutoff = datetime.now(timezone.utc) - timedelta(days=settings.cooldown_days)
    recent_contact = (
        db.query(RetentionLog)
        .filter(
            RetentionLog.customer_id == customer_id,
            RetentionLog.message_sent.is_(True),
            RetentionLog.created_at >= cutoff,
        )
        .first()
    )
    return recent_contact is not None