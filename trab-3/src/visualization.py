"""Geração de gráficos de diagnóstico e avaliação para a MLP."""

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve

sns.set_theme(style="whitegrid", context="notebook")


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: Path,
) -> None:
    """Plota a matriz de confusão com contagens absolutas e percentuais."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    total = cm.sum()
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / total * 100.0) if total > 0 else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=1.0,
        linecolor="white",
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Classe Predita", fontsize=11, fontweight="bold")
    ax.set_ylabel("Classe Real", fontsize=11, fontweight="bold")
    ax.set_title("Matriz de Confusão — MLP (Hold-out 20%)", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_loss_curve(loss_curve: Sequence[float], save_path: Path) -> None:
    """Plota a evolução da função de perda (Log-Loss) ao longo das épocas."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = np.arange(1, len(loss_curve) + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(epochs, loss_curve, color="#1f77b4", linewidth=2.2, label="Loss de Treino")
    ax.set_xlabel("Época (Iteração)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax.set_title("Curva de Convergência da Rede Neural MLP", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_roc_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    roc_auc: float,
    save_path: Path,
) -> None:
    """Plota a curva ROC com área sob a curva (AUC)."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot(fpr, tpr, color="#d62728", linewidth=2.3, label=f"MLP (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.4, label="Classificador Aleatório")
    ax.set_xlabel("Taxa de Falsos Positivos (FPR)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)", fontsize=11, fontweight="bold")
    ax.set_title("Curva ROC — Breast Cancer Wisconsin (UCI)", fontsize=13, fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_architecture_comparison(exp_df: pd.DataFrame, save_path: Path) -> None:
    """Plota comparativo de F1-Macro entre topologias e funções de ativação."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    subset = exp_df[exp_df["experiment_group"] == "topologia_x_ativacao"].copy()

    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    sns.barplot(
        data=subset,
        x="hidden_layers",
        y="f1_macro_mean",
        hue="activation",
        palette="viridis",
        ax=ax,
    )
    ax.set_ylim(0.90, 1.00)
    ax.set_xlabel("Topologia das Camadas Ocultas", fontsize=11, fontweight="bold")
    ax.set_ylabel("F1-Score Macro Médio (5-Fold CV)", fontsize=11, fontweight="bold")
    ax.set_title("Comparação de Arquiteturas e Funções de Ativação da MLP", fontsize=13, fontweight="bold", pad=12)
    ax.legend(title="Ativação", loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_cv_metrics_boxplot(folds_df: pd.DataFrame, save_path: Path) -> None:
    """Plota a distribuição das métricas nos k folds da Validação Cruzada."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    melted = folds_df.melt(
        id_vars=["fold"],
        value_vars=["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"],
        var_name="Métrica",
        value_name="Valor",
    )
    label_map = {
        "accuracy": "Acurácia",
        "precision_macro": "Precisão (Macro)",
        "recall_macro": "Recall (Macro)",
        "f1_macro": "F1-Score (Macro)",
        "roc_auc": "ROC-AUC",
    }
    melted["Métrica"] = melted["Métrica"].map(label_map)

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    sns.boxplot(data=melted, x="Métrica", y="Valor", palette="pastel", ax=ax)
    sns.stripplot(data=melted, x="Métrica", y="Valor", color="#222222", size=6, ax=ax)
    ax.set_ylim(0.90, 1.01)
    ax.set_xlabel("Métrica de Avaliação", fontsize=11, fontweight="bold")
    ax.set_ylabel("Pontuação nos Folds", fontsize=11, fontweight="bold")
    ax.set_title("Estabilidade da MLP na Validação Cruzada Estratificada (5-Fold)", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
