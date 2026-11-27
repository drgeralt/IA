"""Estudo sistemático de hiperparâmetros (alpha x gamma) para Q-Learning."""

from typing import Iterable, Optional

import pandas as pd

from .config import (
    ALPHA_GRID,
    DEFAULT_EPISODES,
    DEFAULT_EPSILON_DECAY,
    DEFAULT_EPSILON_MIN,
    DEFAULT_EPSILON_START,
    DEFAULT_MAX_STEPS,
    GAMMA_GRID,
    RANDOM_STATE,
)
from .environment import make_environment
from .q_learning import QLearningAgent


def run_hyperparameter_study(
    env_name: str,
    is_slippery: bool = False,
    alphas: Iterable[float] = ALPHA_GRID,
    gammas: Iterable[float] = GAMMA_GRID,
    episodes: int = DEFAULT_EPISODES,
    max_steps: int = DEFAULT_MAX_STEPS,
    epsilon_start: float = DEFAULT_EPSILON_START,
    epsilon_min: float = DEFAULT_EPSILON_MIN,
    epsilon_decay: float = DEFAULT_EPSILON_DECAY,
    seed: int = RANDOM_STATE,
    eval_episodes: int = 10,
) -> pd.DataFrame:
    """Avalia combinações (alpha, gamma) e retorna tabela ordenada por desempenho."""
    records = []
    for alpha in alphas:
        for gamma in gammas:
            env = make_environment(env_name, is_slippery=is_slippery)
            n_states = env.observation_space.n
            n_actions = env.action_space.n

            agent = QLearningAgent(
                n_states=n_states,
                n_actions=n_actions,
                alpha=alpha,
                gamma=gamma,
                epsilon_start=epsilon_start,
                epsilon_min=epsilon_min,
                epsilon_decay=epsilon_decay,
                seed=seed,
            )
            train_res = agent.train(
                env,
                episodes=episodes,
                max_steps=max_steps,
                seed=seed,
                snapshot_interval=0,
            )
            eval_res = agent.evaluate(env, episodes=eval_episodes, max_steps=max_steps, seed=seed)
            env.close()

            tail_window = max(1, min(50, len(train_res["rewards"])))
            records.append(
                {
                    "alpha": float(alpha),
                    "gamma": float(gamma),
                    "eval_mean_reward": eval_res["mean_reward"],
                    "eval_mean_steps": eval_res["mean_steps"],
                    "eval_success_rate": eval_res["success_rate"],
                    "train_last50_mean_reward": float(
                        sum(train_res["rewards"][-tail_window:]) / tail_window
                    ),
                }
            )

    df = pd.DataFrame(records)
    return df.sort_values(
        by=["eval_mean_reward", "eval_success_rate", "eval_mean_steps"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
