from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    churn_threshold: float = 0.75
    cooldown_days: int = 30

    database_url: str = "sqlite:///./data/churn_action.db"
    mlflow_tracking_uri: str = "sqlite:///./mlflow.db"
    model_path: str = "models/churn_model.joblib"

    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    enable_notifications: bool = False

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


settings = Settings()