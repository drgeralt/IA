"""Carregamento, inspeção e exportação da base Breast Cancer Wisconsin (UCI)."""

from pathlib import Path
from typing import Tuple, Dict, Any, List

import pandas as pd
from sklearn.datasets import load_breast_cancer

from .config import DATA_PATH


def load_breast_cancer_dataset(
    save_csv: bool = True,
    csv_path: Path = DATA_PATH,
) -> Tuple[pd.DataFrame, pd.Series, List[str], List[str]]:
    """Carrega o dataset Breast Cancer Wisconsin (UCI) via Scikit-Learn.

    Args:
        save_csv: Se True, exporta uma cópia local em CSV para rastreabilidade.
        csv_path: Caminho de destino para o arquivo CSV.

    Returns:
        Tupla (X, y, feature_names, target_names).
    """
    dataset = load_breast_cancer(as_frame=True)
    X: pd.DataFrame = dataset.data.copy()
    y: pd.Series = dataset.target.copy()
    feature_names = list(dataset.feature_names)
    target_names = ["Maligno", "Benigno"]

    if save_csv:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        full_df = X.copy()
        full_df["target"] = y
        full_df.to_csv(csv_path, index=False)

    return X, y, feature_names, target_names


def inspect_dataset(X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """Extrai estatísticas descritivas básicas da base carregada."""
    counts = y.value_counts().sort_index()
    total = len(y)
    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "missing_values": int(X.isna().sum().sum() + y.isna().sum()),
        "maligno_count": int(counts.get(0, 0)),
        "benigno_count": int(counts.get(1, 0)),
        "maligno_pct": float(counts.get(0, 0) / total * 100.0),
        "benigno_pct": float(counts.get(1, 0) / total * 100.0),
    }
