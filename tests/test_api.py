import sys
from pathlib import Path

# Garante que a raiz do projeto esteja no PYTHONPATH
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src import api, database, notifier
from src.config import settings
from src.database import Base


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Cria uma instância da API conectada a um SQLite isolado e sem envio real ao Telegram."""
    test_db_path = tmp_path / "test_churn_action.db"
    test_engine = create_engine(
        f"sqlite:///{test_db_path}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

    # Redireciona todas as sessões de banco para o banco temporário de teste
    monkeypatch.setattr(database, "engine", test_engine)
    monkeypatch.setattr(database, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(api, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(notifier, "SessionLocal", TestingSessionLocal)

    # Garante regras determinísticas e bloqueia chamadas externas ao Telegram
    monkeypatch.setattr(settings, "churn_threshold", 0.75)
    monkeypatch.setattr(settings, "cooldown_days", 30)
    monkeypatch.setattr(settings, "enable_notifications", False)

    Base.metadata.create_all(bind=test_engine)

    with TestClient(api.app) as test_client:
        yield test_client

    Base.metadata.drop_all(bind=test_engine)
    test_engine.dispose()


def _build_customer_payload(
    customer_id: str = "CUST-1001",
    customer_name: str = "Ana Lima",
) -> dict:
    return {
        "customer_id": customer_id,
        "customer_name": customer_name,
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


def _mock_model_probability(monkeypatch: pytest.MonkeyPatch, probability: float) -> None:
    """Substitui a inferência ML por uma probabilidade controlada para testes de regra."""

    def _fake_predict_and_explain(customer_data: dict) -> dict:
        name = customer_data.get("customer_name", "Cliente")
        return {
            "churn_probability": probability,
            "threshold": settings.churn_threshold,
            "trigger_action": probability >= settings.churn_threshold,
            "top_risk_feature": "Contract",
            "top_risk_label": "Contrato mensal sem fidelidade",
            "top_risk_shap_impact": 0.62,
            "top_3_factors": [
                {"feature": "Contract", "shap_impact": 0.62},
                {"feature": "MonthlyCharges", "shap_impact": 0.31},
                {"feature": "tenure", "shap_impact": 0.24},
            ],
            "retention_message": f"Olá {name}! Liberamos 15% de desconto no plano anual.",
        }

    monkeypatch.setattr(api, "predict_and_explain", _fake_predict_and_explain)


def test_health_check(client: TestClient):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["churn_threshold"] == 0.75
    assert body["cooldown_days"] == 30


def test_below_threshold_skips_action(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    """Probabilidade de 74.9% (abaixo de 75%) não deve disparar mensagem."""
    _mock_model_probability(monkeypatch, probability=0.749)

    response = client.post("/predict", json=_build_customer_payload(customer_id="CUST-LOW"))
    assert response.status_code == 200

    data = response.json()
    assert data["churn_probability"] == 0.749
    assert data["action_status"] == "NO_ACTION_BELOW_THRESHOLD"
    assert data["in_cooldown"] is False

    history = client.get("/history").json()
    assert len(history) == 1
    assert history[0]["customer_id"] == "CUST-LOW"
    assert history[0]["message_sent"] is False


def test_exact_75_percent_threshold_triggers_dispatch(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Probabilidade exata de 75.0% deve agendar o disparo e marcar envio no banco."""
    _mock_model_probability(monkeypatch, probability=0.75)

    response = client.post("/predict", json=_build_customer_payload(customer_id="CUST-EDGE"))
    assert response.status_code == 200

    data = response.json()
    assert data["churn_probability"] == 0.75
    assert data["action_status"] == "DISPATCH_SCHEDULED"
    assert data["in_cooldown"] is False

    # TestClient executa BackgroundTasks antes de retornar; logo message_sent já deve ser True
    history = client.get("/history").json()
    assert len(history) == 1
    assert history[0]["customer_id"] == "CUST-EDGE"
    assert history[0]["message_sent"] is True


def test_cooldown_blocks_duplicate_and_reset_restores_dispatch(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """Valida o bloqueio anti-spam em chamadas repetidas e a liberação via DELETE /cooldown."""
    _mock_model_probability(monkeypatch, probability=0.86)
    payload = _build_customer_payload(customer_id="CUST-9042", customer_name="Carlos Silva")

    # 1ª requisição: dispara normalmente
    first_resp = client.post("/predict", json=payload)
    assert first_resp.status_code == 200
    assert first_resp.json()["action_status"] == "DISPATCH_SCHEDULED"
    assert first_resp.json()["in_cooldown"] is False

    # 2ª requisição seguida: bloqueada pelo cooldown de 30 dias
    second_resp = client.post("/predict", json=payload)
    assert second_resp.status_code == 200
    assert second_resp.json()["action_status"] == "SKIPPED_COOLDOWN"
    assert second_resp.json()["in_cooldown"] is True

    # Verifica que apenas 1 mensagem foi efetivamente enviada entre os 2 logs registrados
    history = client.get("/history").json()
    assert len(history) == 2
    sent_flags = [item["message_sent"] for item in history]
    assert sent_flags.count(True) == 1

    # Reseta o cooldown do cliente
    reset_resp = client.delete("/cooldown/CUST-9042")
    assert reset_resp.status_code == 200
    assert reset_resp.json() == {"customer_id": "CUST-9042", "records_reset": 1}

    # 3ª requisição após reset: volta a disparar normalmente
    third_resp = client.post("/predict", json=payload)
    assert third_resp.status_code == 200
    assert third_resp.json()["action_status"] == "DISPATCH_SCHEDULED"
    assert third_resp.json()["in_cooldown"] is False


def test_cooldown_is_isolated_per_customer(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
):
    """O cooldown de um cliente não deve bloquear disparos para outros clientes."""
    _mock_model_probability(monkeypatch, probability=0.82)

    resp_a = client.post("/predict", json=_build_customer_payload(customer_id="CUST-A"))
    resp_b = client.post("/predict", json=_build_customer_payload(customer_id="CUST-B"))

    assert resp_a.json()["action_status"] == "DISPATCH_SCHEDULED"
    assert resp_b.json()["action_status"] == "DISPATCH_SCHEDULED"