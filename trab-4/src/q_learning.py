"""Implementação do agente Q-Learning tabular com callbacks e snapshots."""

from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np


EpisodeCallback = Callable[[int, float, int, float, np.ndarray], None]


class QLearningAgent:
    """Agente tabular Off-Policy TD Control (Q-Learning)."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.99,
        seed: int = 42,
    ) -> None:
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon_start)
        self.epsilon_start = float(epsilon_start)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.q_table = np.zeros((self.n_states, self.n_actions), dtype=np.float64)

    def select_action(self, state: int, epsilon: Optional[float] = None) -> int:
        """Seleciona uma ação usando a política epsilon-greedy com desempate aleatório."""
        eps = self.epsilon if epsilon is None else float(epsilon)
        if self.rng.random() < eps:
            return int(self.rng.integers(0, self.n_actions))
        q_values = self.q_table[state]
        best_actions = np.flatnonzero(q_values == np.max(q_values))
        return int(self.rng.choice(best_actions))

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
    ) -> float:
        """Aplica a equação de Bellman para Q-Learning e retorna o erro TD."""
        best_next = 0.0 if terminated else float(np.max(self.q_table[next_state]))
        td_target = float(reward) + self.gamma * best_next
        td_error = td_target - self.q_table[state, action]
        self.q_table[state, action] += self.alpha * td_error
        return float(td_error)

    def decay_epsilon(self) -> float:
        """Aplica decaimento exponencial em epsilon respeitando o piso mínimo."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def train(
        self,
        env: gym.Env,
        episodes: int = 500,
        max_steps: int = 200,
        seed: Optional[int] = None,
        callback: Optional[EpisodeCallback] = None,
        snapshot_interval: int = 50,
    ) -> Dict[str, Any]:
        """Treina o agente no ambiente Gymnasium por N episódios."""
        train_seed = self.seed if seed is None else int(seed)
        env.action_space.seed(train_seed)

        rewards_history: List[float] = []
        steps_history: List[int] = []
        epsilon_history: List[float] = []
        snapshots: List[Tuple[int, np.ndarray]] = []

        for ep in range(1, episodes + 1):
            state, _ = env.reset(seed=train_seed if ep == 1 else None)
            state = int(state)
            total_reward = 0.0
            steps = 0

            for _ in range(max_steps):
                action = self.select_action(state)
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_state = int(next_state)

                self.update(state, action, float(reward), next_state, bool(terminated))

                total_reward += float(reward)
                steps += 1
                state = next_state

                if terminated or truncated:
                    break

            current_eps = self.epsilon
            self.decay_epsilon()

            rewards_history.append(total_reward)
            steps_history.append(steps)
            epsilon_history.append(current_eps)

            if snapshot_interval > 0 and (ep == 1 or ep % snapshot_interval == 0 or ep == episodes):
                snapshots.append((ep, self.q_table.copy()))

            if callback is not None:
                callback(ep, total_reward, steps, current_eps, self.q_table)

        return {
            "rewards": rewards_history,
            "steps": steps_history,
            "epsilons": epsilon_history,
            "snapshots": snapshots,
            "q_table": self.q_table.copy(),
        }

    def evaluate(
        self,
        env: gym.Env,
        episodes: int = 10,
        max_steps: int = 200,
        seed: Optional[int] = None,
        capture_frames: bool = False,
    ) -> Dict[str, Any]:
        """Avalia a política aprendida com exploração desativada (epsilon=0)."""
        eval_seed = self.seed if seed is None else int(seed)
        rewards: List[float] = []
        steps_list: List[int] = []
        successes = 0
        sample_trajectory: List[Dict[str, Any]] = []

        for ep in range(episodes):
            state, _ = env.reset(seed=eval_seed if ep == 0 else None)
            state = int(state)
            total_reward = 0.0
            steps = 0
            terminated = False

            for _ in range(max_steps):
                action = self.select_action(state, epsilon=0.0)
                q_vals = self.q_table[state].copy()
                next_state, reward, terminated, truncated, _ = env.step(action)
                next_state = int(next_state)

                if ep == 0:
                    frame = env.render() if capture_frames else None
                    sample_trajectory.append(
                        {
                            "step": steps + 1,
                            "state": state,
                            "action": action,
                            "reward": float(reward),
                            "next_state": next_state,
                            "q_values": q_vals,
                            "frame": frame,
                        }
                    )

                total_reward += float(reward)
                steps += 1
                state = next_state

                if terminated or truncated:
                    break

            if terminated and total_reward > -100:
                successes += 1
            rewards.append(total_reward)
            steps_list.append(steps)

        return {
            "mean_reward": float(np.mean(rewards)),
            "std_reward": float(np.std(rewards)),
            "mean_steps": float(np.mean(steps_list)),
            "success_rate": float(successes / episodes),
            "trajectory": sample_trajectory,
        }
