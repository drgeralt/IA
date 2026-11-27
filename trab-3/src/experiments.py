"""Estudo comparativo de arquiteturas, funções de ativação e regularização da MLP."""

from typing import List, Tuple

import pandas as pd

from .config import (
    ACTIVATION_CANDIDATES,
    ALPHA_CANDIDATES,
    CV_FOLDS,
    DEFAULT_ALPHA,
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_MAX_ITER,
    RANDOM_STATE,
    TOPOLOGY_CANDIDATES,
)
from .mlp_pipeline import run_cross_validation


def run_architecture_experiments(
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Compara topologias de camadas ocultas, ativações e regularização L2 via K-Fold."""
    configs: List[Tuple[Tuple[int, ...], str, float, str]] = []

    for topology in TOPOLOGY_CANDIDATES:
        for activation in ACTIVATION_CANDIDATES:
            configs.append((topology, activation, DEFAULT_ALPHA, "topologia_x_ativacao"))

    for alpha in ALPHA_CANDIDATES:
        if alpha != DEFAULT_ALPHA:
            configs.append((DEFAULT_HIDDEN_LAYERS, "relu", alpha, "regularizacao_l2"))

    records = []
    for topology, activation, alpha, group in configs:
        cv_res = run_cross_validation(
            X,
            y,
            hidden_layer_sizes=topology,
            activation=activation,
            alpha=alpha,
            max_iter=DEFAULT_MAX_ITER,
            n_splits=n_splits,
            random_state=random_state,
        )
        summary = cv_res["summary_df"].set_index("metric")
        records.append(
            {
                "experiment_group": group,
                "hidden_layers": str(topology),
                "activation": activation,
                "alpha": alpha,
                "accuracy_mean": float(summary.loc["accuracy", "mean"]),
                "accuracy_std": float(summary.loc["accuracy", "std"]),
                "precision_mean": float(summary.loc["precision_macro", "mean"]),
                "recall_mean": float(summary.loc["recall_macro", "mean"]),
                "f1_macro_mean": float(summary.loc["f1_macro", "mean"]),
                "f1_macro_std": float(summary.loc["f1_macro", "std"]),
                "roc_auc_mean": float(summary.loc["roc_auc", "mean"]),
            }
        )

    df = pd.DataFrame(records)
    return df.sort_values(by=["f1_macro_mean", "accuracy_mean"], ascending=False).reset_index(
        drop=True
    )
