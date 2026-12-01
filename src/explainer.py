from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import settings
from src.preprocess import engineer_features

RISK_REASON_MAP: dict[str, dict[str, str]] = {
    "Contract": {
        "label": "Contrato mensal sem fidelidade",
        "template": (
            "Olá {name}! Preparamos uma condição especial para você migrar para o "
            "plano anual com 15% de desconto nos próximos 3 meses e sem taxa de adesão."
        ),
    },
    "charge_hike_ratio": {
        "label": "Aumento recente na fatura acima da média histórica",
        "template": (
            "Olá {name}! Notamos uma elevação na sua última fatura e liberamos um "
            "crédito de ajuste imediato + 10% de desconto nos próximos 2 meses."
        ),
    },
    "MonthlyCharges": {
        "label": "Valor da fatura mensal elevado",
        "template": (
            "Olá {name}! Revisamos seu pacote atual e liberamos um bônus de benefícios "
            "+ 10% de redução na sua próxima fatura para manter seu plano ativo."
        ),
    },
    "fiber_without_support": {
        "label": "Fibra óptica sem suporte técnico ativo",
        "template": (
            "Olá {name}! Para garantir máxima estabilidade na sua conexão Fibra, "
            "ativamos 60 dias gratuitos de suporte técnico prioritário na sua conta."
        ),
    },
    "is_early_tenure": {
        "label": "Cliente nos primeiros meses de adaptação",
        "template": (
            "Olá {name}! Queremos garantir que seus primeiros meses conosco sejam "
            "excelentes. Liberamos atendimento prioritário sem custo — podemos ajudar em algo?"
        ),
    },
    "tenure": {
        "label": "Tempo de relacionamento recente",
        "template": (
            "Olá {name}! Preparamos um benefício exclusivo de boas-vindas com bônus "
            "de velocidade e suporte dedicado gratuito neste mês."
        ),
    },
    "protection_addons_count": {
        "label": "Pacote básico sem serviços de proteção e suporte",
        "template": (
            "Olá {name}! Liberamos gratuitamente o combo de Segurança Digital + Suporte "
            "por 3 meses para proteger sua conexão sem alterar sua mensalidade."
        ),
    },
    "TechSupport": {
        "label": "Ausência de suporte técnico ativo",
        "template": (
            "Olá {name}! Ativamos 60 dias gratuitos de assistência técnica especializada "
            "para acompanhar sua conexão."
        ),
    },
    "OnlineSecurity": {
        "label": "Falta de proteção e segurança adicional",
        "template": (
            "Olá {name}! Liberamos gratuitamente o pacote de Segurança Digital por 3 meses "
            "sem custo extra na fatura."
        ),
    },
    "InternetService": {
        "label": "Perfil do serviço de internet contratado",
        "template": (
            "Olá {name}! Identificamos uma oportunidade de otimização de estabilidade na sua "
            "região sem aumento de mensalidade. Gostaria que ativássemos agora?"
        ),
    },
    "PaymentMethod": {
        "label": "Atrito no meio de pagamento utilizado",
        "template": (
            "Olá {name}! Ativando o pagamento automático ou PIX recorrente, você ganha "
            "R$ 20 de crédito imediato na próxima fatura."
        ),
    },
}

DEFAULT_REASON = {
    "label": "Padrão de uso com risco de evasão",
    "template": (
        "Olá {name}! Valorizamos muito você como cliente e liberamos um benefício "
        "exclusivo de fidelidade na sua conta. Responda para ativar!"
    ),
}


@lru_cache(maxsize=1)
def _load_bundle() -> dict[str, Any]:
    model_path = Path(settings.model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo não encontrado em '{model_path}'. Execute 'python -m src.train' primeiro."
        )
    bundle = joblib.load(model_path)
    bundle["shap_explainer"] = shap.TreeExplainer(bundle["base_tree_model"])
    return bundle


def _extract_positive_shap_row(explainer: shap.TreeExplainer, X_proc: np.ndarray) -> np.ndarray:
    shap_values = explainer.shap_values(X_proc)
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])[0]
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[0, :, 1]
    return arr[0]


def _aggregate_shap_by_original_feature(
    shap_row: np.ndarray,
    transformed_names: list[str],
    raw_features: list[str],
) -> dict[str, float]:
    aggregated = {feat: 0.0 for feat in raw_features}
    for col_name, val in zip(transformed_names, shap_row):
        clean_name = col_name.split("__", 1)[-1]
        matched = False
        for raw_feat in raw_features:
            if clean_name == raw_feat or clean_name.startswith(f"{raw_feat}_"):
                aggregated[raw_feat] += float(val)
                matched = True
                break
        if not matched:
            aggregated[clean_name] = float(val)
    return aggregated


def predict_and_explain(customer_data: dict[str, Any]) -> dict[str, Any]:
    """Aplica engenharia de atributos, prediz probabilidade calibrada e extrai motivo SHAP."""
    bundle = _load_bundle()
    preprocessor = bundle["preprocessor"]
    calibrated_model = bundle["calibrated_model"]
    explainer = bundle["shap_explainer"]
    model_features = bundle["numeric_features"] + bundle["categorical_features"]

    df_raw_input = pd.DataFrame([customer_data])
    df_engineered = engineer_features(df_raw_input)
    X_proc = preprocessor.transform(df_engineered[model_features])

    prob = float(calibrated_model.predict_proba(X_proc)[0, 1])
    is_high_risk = prob >= settings.churn_threshold

    shap_row = _extract_positive_shap_row(explainer, X_proc)
    grouped_shap = _aggregate_shap_by_original_feature(
        shap_row, bundle["feature_names"], model_features
    )

    sorted_factors = sorted(grouped_shap.items(), key=lambda x: x[1], reverse=True)
    top_feature, top_impact = sorted_factors[0]

    reason_info = RISK_REASON_MAP.get(top_feature, DEFAULT_REASON)
    customer_name = customer_data.get("customer_name") or customer_data.get("customer_id", "Cliente")
    personalized_message = reason_info["template"].format(name=customer_name)

    return {
        "churn_probability": round(prob, 4),
        "threshold": settings.churn_threshold,
        "trigger_action": is_high_risk,
        "top_risk_feature": top_feature,
        "top_risk_label": reason_info["label"],
        "top_risk_shap_impact": round(top_impact, 4),
        "top_3_factors": [
            {"feature": feat, "shap_impact": round(val, 4)}
            for feat, val in sorted_factors[:3]
        ],
        "retention_message": personalized_message,
    }