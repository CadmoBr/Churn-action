from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

DATASET_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
RAW_DATA_PATH = Path("data/raw/telco_churn.csv")
PROCESSED_DATA_PATH = Path("data/processed/telco_churn_clean.csv")

BASE_NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
ENGINEERED_NUMERIC_FEATURES = [
    "charge_hike_ratio",
    "protection_addons_count",
    "is_early_tenure",
    "fiber_without_support",
]
NUMERIC_FEATURES = BASE_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling",
    "Partner",
    "Dependents",
]


def download_raw_if_missing(raw_path: Path = RAW_DATA_PATH) -> None:
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    if not raw_path.exists():
        print(f"Baixando dataset bruto para {raw_path}...")
        urllib.request.urlretrieve(DATASET_URL, raw_path)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica limpeza determinística e cria variáveis de negócio (usada no treino e na API)."""
    data = df.copy()

    # Elimina redundância categórica que dilui a importância no One-Hot Encoding
    for col in ("OnlineSecurity", "TechSupport"):
        if col in data.columns:
            data[col] = data[col].replace({"No internet service": "No"})

    # Coerência financeira entre tempo de casa e faturamento acumulado
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data.loc[data["tenure"] == 0, "TotalCharges"] = 0.0
    data["TotalCharges"] = data["TotalCharges"].fillna(data["MonthlyCharges"] * data["tenure"])

    # 1. Detecta aumento recente na fatura em relação à média histórica do cliente
    safe_tenure = np.where(data["tenure"] > 0, data["tenure"], 1)
    historical_avg = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / safe_tenure,
        data["MonthlyCharges"],
    )
    historical_avg = np.maximum(historical_avg, 1.0)
    data["charge_hike_ratio"] = np.clip(data["MonthlyCharges"] / historical_avg, 0.5, 2.5)

    # 2. Quantidade de serviços adicionais de proteção/suporte ativos (0 a 2)
    data["protection_addons_count"] = (
        (data["OnlineSecurity"] == "Yes").astype(int)
        + (data["TechSupport"] == "Yes").astype(int)
    )

    # 3. Faixa crítica inicial de relacionamento (primeiros 6 meses)
    data["is_early_tenure"] = (data["tenure"] <= 6).astype(int)

    # 4. Interação de risco: Fibra Óptica sem suporte técnico dedicado
    data["fiber_without_support"] = (
        (data["InternetService"] == "Fiber optic") & (data["TechSupport"] == "No")
    ).astype(int)

    return data


def run_preprocessing(
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
) -> pd.DataFrame:
    """Executa auditoria, limpeza e salva a base tratada em data/processed/."""
    download_raw_if_missing(raw_path)
    df_raw = pd.read_csv(raw_path)

    initial_rows = len(df_raw)
    if "customerID" in df_raw.columns:
        df_raw = df_raw.drop_duplicates(subset=["customerID"])
    df_raw = df_raw.drop_duplicates()

    hidden_nulls = int(pd.to_numeric(df_raw["TotalCharges"], errors="coerce").isna().sum())

    df_clean = engineer_features(df_raw)
    df_clean["Churn"] = (df_clean["Churn"].astype(str).str.strip() == "Yes").astype(int)

    selected_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["Churn"]
    df_final = df_clean[selected_cols].copy()

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df_final.to_csv(processed_path, index=False)

    churn_rate = df_final["Churn"].mean() * 100
    print("\n=== Auditoria & Limpeza Concluídas ===")
    print(f"Registros originais:       {initial_rows}")
    print(f"Registros após limpeza:    {len(df_final)}")
    print(f"Nulos ocultos corrigidos:  {hidden_nulls}")
    print(f"Taxa real de Churn:        {churn_rate:.2f}%")
    print(f"Atributos finais:          {len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)}")
    print(f"Base salva em:             {processed_path}")

    return df_final


def load_clean_dataset(processed_path: Path = PROCESSED_DATA_PATH) -> pd.DataFrame:
    if not processed_path.exists():
        return run_preprocessing(processed_path=processed_path)
    return pd.read_csv(processed_path)


if __name__ == "__main__":
    run_preprocessing()