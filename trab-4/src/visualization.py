"""Visualizações em alta resolução e animação GIF para o Q-Learning."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from PIL import Image

sns.set_theme(style="whitegrid", context="notebook")


def plot_learning_curve(
    rewards: Sequence[float],
    epsilons: Sequence[float],
    save_path: Optional[Path] = None,
    window: int = 25,
) -> plt.Figure:
    """Plota recompensa por episódio, média móvel e decaimento de epsilon."""
    episodes = np.arange(1, len(rewards) + 1)
    rewards_series = pd.Series(rewards)
    rolling = rewards_series.rolling(window=min(window, len(rewards)), min_periods=1).mean()

    fig, ax1 = plt.subplots(figsize=(8.8, 5.0))
    ax1.plot(episodes, rewards, color="#aec7e8", alpha=0.55, linewidth=1.0, label="Recompensa por Episódio")
    ax1.plot(episodes, rolling, color="#1f77b4", linewidth=2.3, label=f"Média Móvel ({window} ep.)")
    ax1.set_xlabel("Episódio", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Recompensa Total", fontsize=11, fontweight="bold", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")

    ax2 = ax1.twinx()
    ax2.plot(episodes, epsilons, color="#d62728", linestyle="--", linewidth=1.8, label="Epsilon (ε)")
    ax2.set_ylabel("Taxa de Exploração (ε)", fontsize=11, fontweight="bold", color="#d62728")
    ax2.tick_params(axis="y", labelcolor="#d62728")
    ax2.set_ylim(-0.05, 1.05)

    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower right")
    ax1.set_title("Curva de Aprendizado Q-Learning e Decaimento de ε", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_q_table_heatmap(
    q_table: np.ndarray,
    action_names: Sequence[str],
    save_path: Optional[Path] = None,
    max_states: int = 48,
) -> plt.Figure:
    """Plota o heatmap da Matriz Q(s, a)."""
    n_states = q_table.shape[0]
    display_q = q_table[:max_states]
    state_labels = [f"S{i}" for i in range(display_q.shape[0])]

    fig_height = max(5.0, min(14.0, display_q.shape[0] * 0.28))
    fig, ax = plt.subplots(figsize=(8.2, fig_height))
    sns.heatmap(
        display_q,
        annot=display_q.shape[0] <= 48,
        fmt=".2f",
        cmap="RdYlGn",
        center=0.0,
        xticklabels=action_names,
        yticklabels=state_labels,
        linewidths=0.4,
        linecolor="#eeeeee",
        annot_kws={"size": 7},
        ax=ax,
    )
    ax.set_xlabel("Ação (a)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Estado (s)", fontsize=11, fontweight="bold")
    suffix = f" (primeiros {max_states} de {n_states} estados)" if n_states > max_states else ""
    ax.set_title(f"Heatmap da Matriz Q(s, a){suffix}", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_policy_grid(
    q_table: np.ndarray,
    grid_info: Dict[str, Any],
    action_arrows: Dict[int, str],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plota o mapa de valores V(s) = max_a Q(s, a) com setas da política ótima."""
    n_rows = grid_info["n_rows"]
    n_cols = grid_info["n_cols"]
    grid = grid_info["grid"]
    terminal_cells = grid_info["terminal_cells"]

    v_grid = np.max(q_table, axis=1).reshape(n_rows, n_cols)
    policy_grid = np.argmax(q_table, axis=1).reshape(n_rows, n_cols)

    annot = np.empty((n_rows, n_cols), dtype=object)
    for r in range(n_rows):
        for c in range(n_cols):
            cell_type = grid[r, c]
            if (r, c) in terminal_cells:
                annot[r, c] = "META (G)" if cell_type == "G" else ("PENHASCO" if cell_type == "C" else "BURACO")
            else:
                arrow = action_arrows.get(int(policy_grid[r, c]), "?")
                prefix = "INÍCIO\n" if cell_type == "S" else ""
                annot[r, c] = f"{prefix}{arrow}\n({v_grid[r, c]:.1f})"

    fig_w = max(6.5, n_cols * 0.95)
    fig_h = max(4.2, n_rows * 1.1)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    sns.heatmap(
        v_grid,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        cbar=True,
        linewidths=1.0,
        linecolor="white",
        annot_kws={"size": 9, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("Mapa de Valores V(s) e Política Ótima π*(s)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Coluna", fontsize=10, fontweight="bold")
    ax.set_ylabel("Linha", fontsize=10, fontweight="bold")
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def plot_hyperparameter_study(
    df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Plota heatmap da recompensa média de avaliação em função de (alpha x gamma)."""
    pivot = df.pivot(index="alpha", columns="gamma", values="eval_mean_reward")

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="viridis",
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": 10, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("Fator de Desconto (γ)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Taxa de Aprendizado (α)", fontsize=11, fontweight="bold")
    ax.set_title("Estudo de Hiperparâmetros: Recompensa Média (α × γ)", fontsize=13, fontweight="bold", pad=12)
    fig.tight_layout()

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=300)
        plt.close(fig)
    return fig


def render_grid_trajectory_gif(
    trajectory: List[Dict[str, Any]],
    grid_info: Dict[str, Any],
    action_names: Sequence[str],
    save_path: Path,
    duration_ms: int = 450,
) -> None:
    """Gera GIF animado da trajetória do agente treinado em ambientes de grade."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    n_rows = grid_info["n_rows"]
    n_cols = grid_info["n_cols"]
    grid = grid_info["grid"]

    states_seq = [trajectory[0]["state"]] + [step["next_state"] for step in trajectory]
    frames: List[Image.Image] = []

    color_map = {"F": 0, "S": 1, "C": 2, "H": 2, "G": 3}
    base_colors = np.zeros((n_rows, n_cols))
    for r in range(n_rows):
        for c in range(n_cols):
            base_colors[r, c] = color_map.get(grid[r, c], 0)

    for idx, state in enumerate(states_seq):
        ag_r, ag_c = divmod(state, n_cols)
        fig, ax = plt.subplots(figsize=(max(6.0, n_cols * 0.75), max(3.5, n_rows * 0.9)))
        cmap = matplotlib.colors.ListedColormap(["#f0f4f8", "#cfe2ff", "#f8d7da", "#d1e7dd"])
        ax.imshow(base_colors, cmap=cmap, vmin=0, vmax=3)

        for r in range(n_rows):
            for c in range(n_cols):
                label = grid[r, c]
                if (r, c) == (ag_r, ag_c):
                    ax.text(c, r, "A", ha="center", va="center", fontsize=14, fontweight="bold", color="#0d6efd")
                elif label in ("S", "G", "C", "H"):
                    ax.text(c, r, label, ha="center", va="center", fontsize=10, fontweight="bold", color="#333333")

        ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
        ax.grid(which="minor", color="#adb5bd", linestyle="-", linewidth=1)
        ax.tick_params(which="both", bottom=False, left=False, labelbottom=False, labelleft=False)

        if idx == 0:
            title = "Passo 0 — Estado Inicial"
        else:
            step_info = trajectory[idx - 1]
            act_name = action_names[step_info["action"]]
            title = f"Passo {idx} — Ação: {act_name} | Recompensa: {step_info['reward']:.1f}"
        ax.set_title(title, fontsize=11, fontweight="bold")
        fig.tight_layout()

        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(buf).convert("RGB"))
        plt.close(fig)

    if frames:
        frames[0].save(
            save_path,
            save_all=True,
            append_images=frames[1:],
            duration=duration_ms,
            loop=0,
        )
