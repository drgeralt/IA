"""Factory de ambientes Gymnasium e helpers de grade/metadados."""

from typing import Any, Dict, List, Optional

import gymnasium as gym
import numpy as np

from .config import ENV_METADATA


def canonical_env_name(env_name: str) -> str:
    """Normaliza o nome do ambiente para a chave de metadados."""
    lower = env_name.strip().lower()
    if lower in ("cliffwalking", "cliffwalking-v0", "cliffwalking-v1"):
        return "CliffWalking"
    if lower in ("frozenlake", "frozenlake-v1"):
        return "FrozenLake-v1"
    if lower in ("taxi", "taxi-v3"):
        return "Taxi-v3"
    raise ValueError(f"Ambiente não suportado: {env_name}")


def resolve_env_id(env_name: str) -> str:
    """Resolve o ID exato do Gymnasium compatível com a versão instalada."""
    canonical = canonical_env_name(env_name)
    if canonical == "CliffWalking":
        if "CliffWalking-v1" in gym.registry:
            return "CliffWalking-v1"
        return "CliffWalking-v0"
    return canonical


def make_environment(
    env_name: str,
    is_slippery: bool = False,
    render_mode: Optional[str] = None,
) -> gym.Env:
    """Instancia um ambiente discreto do Gymnasium."""
    canonical = canonical_env_name(env_name)
    env_id = resolve_env_id(canonical)
    kwargs: Dict[str, Any] = {}
    if render_mode is not None:
        kwargs["render_mode"] = render_mode
    if canonical == "FrozenLake-v1":
        kwargs["is_slippery"] = is_slippery
    return gym.make(env_id, **kwargs)


def get_action_names(env_name: str) -> List[str]:
    """Retorna os nomes legíveis das ações do ambiente."""
    return list(ENV_METADATA[canonical_env_name(env_name)]["action_names"])


def get_action_arrows(env_name: str) -> Dict[int, str]:
    """Retorna o mapa de ação -> símbolo de seta."""
    return dict(ENV_METADATA[canonical_env_name(env_name)]["action_arrows"])


def get_grid_info(env_name: str, env: gym.Env) -> Optional[Dict[str, Any]]:
    """Extrai estrutura de grade (para CliffWalking e FrozenLake-v1)."""
    canonical = canonical_env_name(env_name)
    if canonical == "CliffWalking":
        grid = np.full((4, 12), "F", dtype="<U1")
        grid[3, 0] = "S"
        grid[3, 1:11] = "C"
        grid[3, 11] = "G"
        return {
            "n_rows": 4,
            "n_cols": 12,
            "grid": grid,
            "terminal_cells": {(3, c) for c in range(1, 12)},
            "cliff_cells": {(3, c) for c in range(1, 11)},
            "goal_cell": (3, 11),
            "start_cell": (3, 0),
        }

    if canonical == "FrozenLake-v1":
        desc = env.unwrapped.desc.astype(str)
        n_rows, n_cols = desc.shape
        holes = set()
        goal = None
        start = None
        for r in range(n_rows):
            for c in range(n_cols):
                if desc[r, c] == "H":
                    holes.add((r, c))
                elif desc[r, c] == "G":
                    goal = (r, c)
                elif desc[r, c] == "S":
                    start = (r, c)
        return {
            "n_rows": n_rows,
            "n_cols": n_cols,
            "grid": desc,
            "terminal_cells": holes | ({goal} if goal else set()),
            "cliff_cells": holes,
            "goal_cell": goal,
            "start_cell": start,
        }

    return None
