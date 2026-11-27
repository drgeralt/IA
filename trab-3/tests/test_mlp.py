"""Testes unitários para o pipeline de classificação com MLP (trab-3)."""

import numpy as np

from src.data_loader import load_breast_cancer_dataset
from src.mlp_pipeline import run_holdout_evaluation, split_holdout


def test_dataset_loading_and_shape() -> None:
    """Valida 569 amostras, 30 atributos e ausência de valores ausentes."""
    X, y, feature_names, target_names = load_breast_cancer_dataset(save_csv=False)
    assert X.shape == (569, 30)
    assert y.shape == (569,)
    assert len(feature_names) == 30
    assert target_names == ["Maligno", "Benigno"]
    assert int(X.isna().sum().sum()) == 0
    assert int(y.isna().sum()) == 0


def test_stratified_holdout_split_preserves_ratio() -> None:
    """Garante que a divisão Hold-out estratificada preserva a proporção das classes."""
    X, y, _, _ = load_breast_cancer_dataset(save_csv=False)
    X_train, X_test, y_train, y_test = split_holdout(X, y, test_size=0.20, random_state=42)

    assert len(X_train) + len(X_test) == len(X)
    full_ratio = float(y.mean())
    train_ratio = float(y_train.mean())
    test_ratio = float(y_test.mean())

    assert abs(train_ratio - full_ratio) < 0.01
    assert abs(test_ratio - full_ratio) < 0.01


def test_pipeline_no_data_leakage() -> None:
    """Garante que o StandardScaler no Pipeline é ajustado apenas no conjunto de treino."""
    X, y, _, _ = load_breast_cancer_dataset(save_csv=False)
    res = run_holdout_evaluation(X, y, random_state=42)

    scaler = res["pipeline"].named_steps["scaler"]
    expected_train_mean = res["X_train"].to_numpy().mean(axis=0)
    full_mean = X.to_numpy().mean(axis=0)

    assert np.allclose(scaler.mean_, expected_train_mean, atol=1e-9)
    assert not np.allclose(scaler.mean_, full_mean, atol=1e-6)


def test_mlp_metrics_range_and_quality() -> None:
    """Valida que as métricas estão em [0, 1] e atingem piso >= 0.93 na base UCI."""
    X, y, _, _ = load_breast_cancer_dataset(save_csv=False)
    res = run_holdout_evaluation(X, y, random_state=42)
    m = res["metrics"]

    for key in ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]:
        val = m[key]
        assert 0.0 <= val <= 1.0
        assert val >= 0.93


def test_confusion_matrix_sum() -> None:
    """Garante que a soma das células da matriz de confusão iguala o tamanho do teste."""
    X, y, _, _ = load_breast_cancer_dataset(save_csv=False)
    res = run_holdout_evaluation(X, y, test_size=0.20, random_state=42)
    cm = res["metrics"]["confusion_matrix"]

    assert cm.shape == (2, 2)
    assert int(cm.sum()) == len(res["y_test"])


def test_reproducibility_with_seed() -> None:
    """Mesma semente aleatória deve produzir exatamente as mesmas predições e métricas."""
    X, y, _, _ = load_breast_cancer_dataset(save_csv=False)
    res_a = run_holdout_evaluation(X, y, random_state=42)
    res_b = run_holdout_evaluation(X, y, random_state=42)

    assert np.array_equal(res_a["y_pred"], res_b["y_pred"])
    assert np.allclose(res_a["y_prob"], res_b["y_prob"])
    assert res_a["metrics"]["accuracy"] == res_b["metrics"]["accuracy"]
