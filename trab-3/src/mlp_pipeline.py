"""Pipeline de treinamento e avaliação da MLP (Hold-out e Cross-Validation)."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    CLASS_NAMES,
    CV_FOLDS,
    DEFAULT_ACTIVATION,
    DEFAULT_ALPHA,
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_MAX_ITER,
    OUTPUT_DIR,
    RANDOM_STATE,
    TEST_SIZE,
)


def build_mlp_pipeline(
    hidden_layer_sizes: Tuple[int, ...] = DEFAULT_HIDDEN_LAYERS,
    activation: str = DEFAULT_ACTIVATION,
    alpha: float = DEFAULT_ALPHA,
    max_iter: int = DEFAULT_MAX_ITER,
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Constrói um Pipeline com StandardScaler + MLPClassifier sem data leakage."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=hidden_layer_sizes,
                    activation=activation,
                    alpha=alpha,
                    solver="adam",
                    max_iter=max_iter,
                    early_stopping=False,
                    random_state=random_state,
                ),
            ),
        ]
    )


def split_holdout(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Realiza divisão estratificada Hold-out (treino / teste)."""
    return train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Calcula todas as métricas de classificação exigidas e matriz de confusão."""
    precision_cls, recall_cls, f1_cls, support_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    metrics: Dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm,
        "per_class": {
            CLASS_NAMES[i]: {
                "precision": float(precision_cls[i]),
                "recall": float(recall_cls[i]),
                "f1": float(f1_cls[i]),
                "support": int(support_cls[i]),
            }
            for i in range(len(CLASS_NAMES))
        },
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if y_prob is not None else None,
    }
    return metrics


def run_holdout_evaluation(
    X: pd.DataFrame,
    y: pd.Series,
    hidden_layer_sizes: Tuple[int, ...] = DEFAULT_HIDDEN_LAYERS,
    activation: str = DEFAULT_ACTIVATION,
    alpha: float = DEFAULT_ALPHA,
    max_iter: int = DEFAULT_MAX_ITER,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Executa treinamento e avaliação completa no cenário Hold-out estratificado."""
    X_train, X_test, y_train, y_test = split_holdout(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_mlp_pipeline(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = compute_classification_metrics(y_test.to_numpy(), y_pred, y_prob)
    report_text = classification_report(
        y_test, y_pred, target_names=list(CLASS_NAMES), digits=4
    )
    mlp_model: MLPClassifier = pipeline.named_steps["mlp"]

    return {
        "pipeline": pipeline,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "metrics": metrics,
        "loss_curve": list(mlp_model.loss_curve_),
        "n_iter": int(mlp_model.n_iter_),
        "classification_report": report_text,
    }


def run_cross_validation(
    X: pd.DataFrame,
    y: pd.Series,
    hidden_layer_sizes: Tuple[int, ...] = DEFAULT_HIDDEN_LAYERS,
    activation: str = DEFAULT_ACTIVATION,
    alpha: float = DEFAULT_ALPHA,
    max_iter: int = DEFAULT_MAX_ITER,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Executa Validação Cruzada Estratificada (k-Fold) com Pipeline."""
    pipeline = build_mlp_pipeline(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        alpha=alpha,
        max_iter=max_iter,
        random_state=random_state,
    )
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "roc_auc": "roc_auc",
    }

    raw_results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring)

    folds_df = pd.DataFrame(
        {
            "fold": np.arange(1, n_splits + 1),
            "accuracy": raw_results["test_accuracy"],
            "precision_macro": raw_results["test_precision_macro"],
            "recall_macro": raw_results["test_recall_macro"],
            "f1_macro": raw_results["test_f1_macro"],
            "roc_auc": raw_results["test_roc_auc"],
        }
    )

    metric_cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
    summary_rows = []
    for col in metric_cols:
        summary_rows.append(
            {
                "metric": col,
                "mean": float(folds_df[col].mean()),
                "std": float(folds_df[col].std(ddof=1)),
                "min": float(folds_df[col].min()),
                "max": float(folds_df[col].max()),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    return {
        "folds_df": folds_df,
        "summary_df": summary_df,
    }


def save_metrics_tables(
    holdout_res: Dict[str, Any],
    cv_res: Dict[str, Any],
    output_dir: Path = OUTPUT_DIR,
) -> None:
    """Exporta as tabelas de métricas de Hold-out e K-Fold para CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    m = holdout_res["metrics"]

    holdout_rows = [
        {"scope": "Maligno (0)", **m["per_class"]["Maligno"]},
        {"scope": "Benigno (1)", **m["per_class"]["Benigno"]},
        {
            "scope": "Macro Avg",
            "precision": m["precision_macro"],
            "recall": m["recall_macro"],
            "f1": m["f1_macro"],
            "support": int(len(holdout_res["y_test"])),
        },
        {
            "scope": "Weighted Avg",
            "precision": m["precision_weighted"],
            "recall": m["recall_weighted"],
            "f1": m["f1_weighted"],
            "support": int(len(holdout_res["y_test"])),
        },
        {
            "scope": "Overall (Accuracy / ROC-AUC)",
            "precision": m["accuracy"],
            "recall": m["roc_auc"],
            "f1": m["f1_macro"],
            "support": int(len(holdout_res["y_test"])),
        },
    ]
    pd.DataFrame(holdout_rows).to_csv(output_dir / "holdout_metrics.csv", index=False)
    cv_res["summary_df"].to_csv(output_dir / "cv_metrics_summary.csv", index=False)
