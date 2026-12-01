import logging
from typing import Any

import httpx

from src.config import settings
from src.database import RetentionLog, SessionLocal

logger = logging.getLogger("churn_action.notifier")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def format_telegram_message(payload: dict[str, Any]) -> str:
    """Monta o texto formatado para envio no Telegram."""
    prob_pct = payload["churn_probability"] * 100
    threshold_pct = payload["threshold"] * 100

    return (
        f"🚨 *ALERTA DE RETENÇÃO — RISCO CRÍTICO ({prob_pct:.1f}%)*\n\n"
        f"👤 *Cliente:* {payload['customer_name']} (`{payload['customer_id']}`)\n"
        f"📊 *Probabilidade de Churn:* {prob_pct:.1f}% (Corte: {threshold_pct:.0f}%)\n"
        f"🔍 *Principal Motivo (SHAP):* {payload['top_risk_label']}\n\n"
        f"💬 *Mensagem de Retenção Disparada:*\n"
        f"_{payload['retention_message']}_"
    )


def send_telegram_message(text: str) -> bool:
    """Envia mensagem via API oficial do Telegram Bot."""
    if not settings.enable_notifications:
        logger.info("[DRY-RUN] Notificações desativadas no .env. Mensagem simulada:\n%s", text)
        return True

    if not settings.telegram_bot_token or not settings.telegram_chat_id:
        logger.warning(
            "TELEGRAM_BOT_TOKEN ou TELEGRAM_CHAT_ID ausentes no .env. Operando em modo simulado."
        )
        return True

    url = f"https://api.telegram.org/bot{settings.telegram_bot_token}/sendMessage"
    body = {
        "chat_id": settings.telegram_chat_id,
        "text": text,
        "parse_mode": "Markdown",
    }

    try:
        with httpx.Client(timeout=10.0) as client:
            response = client.post(url, json=body)
            response.raise_for_status()
        logger.info("Alerta de retenção enviado com sucesso via Telegram.")
        return True
    except httpx.HTTPError as exc:
        logger.error("Falha ao enviar mensagem pelo Telegram: %s", exc)
        return False


def dispatch_retention_in_background(log_id: int, payload: dict[str, Any]) -> None:
    """Executa o envio em background e atualiza o status no SQLite."""
    formatted_text = format_telegram_message(payload)
    success = send_telegram_message(formatted_text)

    if not success:
        return

    db = SessionLocal()
    try:
        log_entry = db.query(RetentionLog).filter(RetentionLog.id == log_id).first()
        if log_entry:
            log_entry.message_sent = True
            db.commit()
            logger.info(
                "Log #%s atualizado: disparo confirmado para cliente %s (cooldown ativo por %d dias).",
                log_id,
                payload["customer_id"],
                settings.cooldown_days,
            )
    finally:
        db.close()