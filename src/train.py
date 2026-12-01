from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import settings
from src.preprocess import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RAW_DATA_PATH,
    load_clean_dataset,
)

# Mantido para compatibilidade com importações do dashboard
load_or_download_data = load_clean_dataset


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def train() -> None:
    df = load_clean_dataset()
    all_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    X = df[all_features].copy()
    y = df["Churn"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train)
    X_test_proc = preprocessor.transform(X_test)
    feature_names = list(preprocessor.get_feature_names_out())

    lgbm_params = {
        "n_estimators": 250,
        "learning_rate": 0.04,
        "num_leaves": 23,
        "min_child_samples": 30,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "random_state": 42,
        "verbose": -1,
    }

    base_tree_model = LGBMClassifier(**lgbm_params)
    base_tree_model.fit(X_train_proc, y_train)

    calibrated_model = CalibratedClassifierCV(
        estimator=LGBMClassifier(**lgbm_params),
        method="isotonic",
        cv=5,
    )
    calibrated_model.fit(X_train_proc, y_train)

    raw_probs = base_tree_model.predict_proba(X_test_proc)[:, 1]
    cal_probs = calibrated_model.predict_proba(X_test_proc)[:, 1]
    preds_at_threshold = (cal_probs >= settings.churn_threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, cal_probs)),
        "pr_auc": float(average_precision_score(y_test, cal_probs)),
        "brier_score_uncalibrated": float(brier_score_loss(y_test, raw_probs)),
        "brier_score_calibrated": float(brier_score_loss(y_test, cal_probs)),
        "precision_at_75": float(
            precision_score(y_test, preds_at_threshold, zero_division=0)
        ),
        "recall_at_75": float(
            recall_score(y_test, preds_at_threshold, zero_division=0)
        ),
        "flagged_customers_pct": float(preds_at_threshold.mean() * 100),
    }

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment("ChurnAction-Retention")

    with mlflow.start_run(run_name="lightgbm-engineered-calibrated"):
        mlflow.log_params(lgbm_params)
        mlflow.log_param("calibration_method", "isotonic")
        mlflow.log_param("feature_count", len(all_features))
        mlflow.log_metrics(metrics)

        model_path = Path(settings.model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)

        artifact = {
            "preprocessor": preprocessor,
            "calibrated_model": calibrated_model,
            "base_tree_model": base_tree_model,
            "feature_names": feature_names,
            "numeric_features": NUMERIC_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
        }
        joblib.dump(artifact, model_path)
        mlflow.log_artifact(str(model_path))

    print("\n=== Treinamento Concluído ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.4f}")
    print(f"Artefato atualizado em: {settings.model_path}")


if __name__ == "__main__":
    train()