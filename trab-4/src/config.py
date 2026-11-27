"""Configurações padrão, hiperparâmetros e metadados dos ambientes."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

DEFAULT_ENV = "CliffWalking"
SUPPORTED_ENVS = ("CliffWalking", "FrozenLake-v1", "Taxi-v3")

RANDOM_STATE = 42
DEFAULT_ALPHA = 0.1
DEFAULT_GAMMA = 0.99
DEFAULT_EPSILON_START = 1.0
DEFAULT_EPSILON_MIN = 0.01
DEFAULT_EPSILON_DECAY = 0.99
DEFAULT_EPISODES = 500
DEFAULT_MAX_STEPS = 200

ALPHA_GRID = [0.05, 0.1, 0.3, 0.5, 0.8]
GAMMA_GRID = [0.5, 0.8, 0.9, 0.95, 0.99]

ENV_METADATA = {
    "CliffWalking": {
        "n_rows": 4,
        "n_cols": 12,
        "action_names": ["Norte (↑)", "Leste (→)", "Sul (↓)", "Oeste (←)"],
        "action_arrows": {0: "↑", 1: "→", 2: "↓", 3: "←"},
        "optimal_reward": -13.0,
    },
    "FrozenLake-v1": {
        "n_rows": 4,
        "n_cols": 4,
        "action_names": ["Esquerda (←)", "Baixo (↓)", "Direita (→)", "Cima (↑)"],
        "action_arrows": {0: "←", 1: "↓", 2: "→", 3: "↑"},
        "optimal_reward": 1.0,
    },
    "Taxi-v3": {
        "n_rows": None,
        "n_cols": None,
        "action_names": ["Sul", "Norte", "Leste", "Oeste", "Pegar", "Deixar"],
        "action_arrows": {0: "↓", 1: "↑", 2: "→", 3: "←", 4: "P", 5: "D"},
        "optimal_reward": None,
    },
}
