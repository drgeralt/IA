"""Ponto de entrada CLI para o treinamento e avaliação da MLP (trab-3)."""

import argparse
from typing import Tuple

from src.config import (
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
from src.data_loader import inspect_dataset, load_breast_cancer_dataset
from src.experiments import run_architecture_experiments
from src.mlp_pipeline import (
    run_cross_validation,
    run_holdout_evaluation,
    save_metrics_tables,
)
from src.visualization import (
    plot_architecture_comparison,
    plot_confusion_matrix,
    plot_cv_metrics_boxplot,
    plot_loss_curve,
    plot_roc_curve,
)


def parse_args() -> argparse.Namespace:
    """Lê argumentos de linha de comando."""
    parser = argparse.ArgumentParser(
        description="Treinamento e avaliação de MLP no Breast Cancer Wisconsin (UCI)."
    )
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="Proporção do conjunto de teste (Hold-out).")
    parser.add_argument("--cv-folds", type=int, default=CV_FOLDS, help="Número de folds na validação cruzada.")
    parser.add_argument(
        "--hidden-layers",
        type=int,
        nargs="+",
        default=list(DEFAULT_HIDDEN_LAYERS),
        help="Tamanhos das camadas ocultas (ex.: 64 32).",
    )
    parser.add_argument(
        "--activation",
        type=str,
        default=DEFAULT_ACTIVATION,
        choices=["relu", "tanh", "logistic"],
        help="Função de ativação das camadas ocultas.",
    )
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Parâmetro de regularização L2.")
    parser.add_argument("--max-iter", type=int, default=DEFAULT_MAX_ITER, help="Máximo de épocas de treinamento.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Semente aleatória para reprodutibilidade.")
    parser.add_argument(
        "--skip-experiments",
        action="store_true",
        help="Pula a varredura comparativa de arquiteturas.",
    )
    return parser.parse_args()


def main() -> None:
    """Executa o pipeline completo: carga, Hold-out, K-Fold, experimentos e gráficos."""
    args = parse_args()
    hidden_layers: Tuple[int, ...] = tuple(args.hidden_layers)

    print("=" * 72)
    print("TRABALHO 3 — REDE NEURAL MLP (BREAST CANCER WISCONSIN - UCI)")
    print("=" * 72)

    X, y, _, _ = load_breast_cancer_dataset(save_csv=True)
    stats = inspect_dataset(X, y)
    print(
        f"[Dataset] Amostras: {stats['n_samples']} | Atributos: {stats['n_features']} | "
        f"Ausentes: {stats['missing_values']}"
    )
    print(
        f"[Classes] Maligno (0): {stats['maligno_count']} ({stats['maligno_pct']:.1f}%) | "
        f"Benigno (1): {stats['benigno_count']} ({stats['benigno_pct']:.1f}%)"
    )

    print("\n--- 1. Avaliação Hold-out Estratificado ---")
    holdout_res = run_holdout_evaluation(
        X,
        y,
        hidden_layer_sizes=hidden_layers,
        activation=args.activation,
        alpha=args.alpha,
        max_iter=args.max_iter,
        test_size=args.test_size,
        random_state=args.seed,
    )
    m = holdout_res["metrics"]
    print(
        f"Configuração: layers={hidden_layers}, activation={args.activation}, "
        f"alpha={args.alpha}, epochs={holdout_res['n_iter']}"
    )
    print(
        f"Acurácia: {m['accuracy']:.4f} | Precisão (Macro): {m['precision_macro']:.4f} | "
        f"Recall (Macro): {m['recall_macro']:.4f} | F1 (Macro): {m['f1_macro']:.4f} | "
        f"ROC-AUC: {m['roc_auc']:.4f}"
    )
    print("\nRelatório por Classe (Hold-out):")
    print(holdout_res["classification_report"])
    print("Matriz de Confusão (linhas=Real [Maligno, Benigno], colunas=Predito):")
    print(m["confusion_matrix"])

    print(f"\n--- 2. Validação Cruzada Estratificada ({args.cv_folds}-Fold) ---")
    cv_res = run_cross_validation(
        X,
        y,
        hidden_layer_sizes=hidden_layers,
        activation=args.activation,
        alpha=args.alpha,
        max_iter=args.max_iter,
        n_splits=args.cv_folds,
        random_state=args.seed,
    )
    for _, row in cv_res["summary_df"].iterrows():
        print(f"  {row['metric']:<16}: {row['mean']:.4f} +/- {row['std']:.4f} (min={row['min']:.4f}, max={row['max']:.4f})")

    save_metrics_tables(holdout_res, cv_res, OUTPUT_DIR)
    plot_confusion_matrix(m["confusion_matrix"], CLASS_NAMES, OUTPUT_DIR / "confusion_matrix.png")
    plot_loss_curve(holdout_res["loss_curve"], OUTPUT_DIR / "loss_curve.png")
    plot_roc_curve(holdout_res["y_test"].to_numpy(), holdout_res["y_prob"], m["roc_auc"], OUTPUT_DIR / "roc_curve.png")
    plot_cv_metrics_boxplot(cv_res["folds_df"], OUTPUT_DIR / "cv_metrics_boxplot.png")

    if not args.skip_experiments:
        print("\n--- 3. Comparação de Arquiteturas, Ativações e Regularização L2 ---")
        exp_df = run_architecture_experiments(X, y, n_splits=args.cv_folds, random_state=args.seed)
        exp_df.to_csv(OUTPUT_DIR / "architecture_experiments.csv", index=False)
        plot_architecture_comparison(exp_df, OUTPUT_DIR / "architecture_comparison.png")
        print(exp_df.head(8).to_string(index=False))

    print(f"\nArtefatos e gráficos salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
