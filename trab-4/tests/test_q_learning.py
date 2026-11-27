"""Testes unitários para o agente Q-Learning tabular (trab-4)."""

import numpy as np

from src.environment import make_environment
from src.q_learning import QLearningAgent


def test_q_table_initialization() -> None:
    """Valida a forma (n_states, n_actions) e inicialização zerada da Matriz Q."""
    agent = QLearningAgent(n_states=48, n_actions=4)
    assert agent.q_table.shape == (48, 4)
    assert np.all(agent.q_table == 0.0)


def test_bellman_update_non_terminal() -> None:
    """Verifica numericamente a atualização de Bellman para transição não terminal."""
    agent = QLearningAgent(n_states=4, n_actions=2, alpha=0.5, gamma=0.9)
    agent.q_table[1] = np.array([2.0, 5.0])  # max_a' Q(1, a') = 5.0
    agent.q_table[0, 1] = 1.0

    # target = -1.0 + 0.9 * 5.0 = 3.5; td_error = 3.5 - 1.0 = 2.5; new_q = 1.0 + 0.5 * 2.5 = 2.25
    td_error = agent.update(state=0, action=1, reward=-1.0, next_state=1, terminated=False)
    assert np.isclose(td_error, 2.5)
    assert np.isclose(agent.q_table[0, 1], 2.25)


def test_bellman_update_terminal() -> None:
    """Garante valor futuro nulo quando terminated=True."""
    agent = QLearningAgent(n_states=4, n_actions=2, alpha=0.5, gamma=0.9)
    agent.q_table[3] = np.array([100.0, 50.0])  # Deve ser ignorado por ser terminal
    agent.q_table[2, 0] = 2.0

    # target = 10.0 + 0 = 10.0; new_q = 2.0 + 0.5 * (10.0 - 2.0) = 6.0
    agent.update(state=2, action=0, reward=10.0, next_state=3, terminated=True)
    assert np.isclose(agent.q_table[2, 0], 6.0)


def test_epsilon_greedy_exploitation_and_exploration() -> None:
    """Valida comportamento puramente guloso (epsilon=0) e exploratório (epsilon=1)."""
    agent = QLearningAgent(n_states=2, n_actions=4, seed=42)
    agent.q_table[0] = np.array([0.1, 0.2, 9.9, 0.3])

    for _ in range(20):
        assert agent.select_action(0, epsilon=0.0) == 2

    actions = {agent.select_action(0, epsilon=1.0) for _ in range(60)}
    assert len(actions) > 1


def test_epsilon_decay_floor() -> None:
    """Garante decaimento monotônico respeitando o piso epsilon_min."""
    agent = QLearningAgent(
        n_states=2,
        n_actions=2,
        epsilon_start=1.0,
        epsilon_min=0.05,
        epsilon_decay=0.5,
    )
    history = [agent.decay_epsilon() for _ in range(15)]
    assert all(history[i] >= history[i + 1] for i in range(len(history) - 1))
    assert np.isclose(history[-1], 0.05)


def test_reproducibility_with_seed() -> None:
    """Mesma seed deve gerar exatamente a mesma Matriz Q após o treinamento."""
    env_a = make_environment("CliffWalking")
    agent_a = QLearningAgent(n_states=48, n_actions=4, seed=42)
    agent_a.train(env_a, episodes=100, max_steps=100, seed=42, snapshot_interval=0)
    env_a.close()

    env_b = make_environment("CliffWalking")
    agent_b = QLearningAgent(n_states=48, n_actions=4, seed=42)
    agent_b.train(env_b, episodes=100, max_steps=100, seed=42, snapshot_interval=0)
    env_b.close()

    assert np.allclose(agent_a.q_table, agent_b.q_table)


def test_cliff_walking_convergence() -> None:
    """Valida convergência do agente à recompensa ótima (-13) em CliffWalking."""
    env = make_environment("CliffWalking")
    agent = QLearningAgent(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        alpha=0.1,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.99,
        seed=42,
    )
    agent.train(env, episodes=500, max_steps=200, seed=42, snapshot_interval=0)
    eval_res = agent.evaluate(env, episodes=5, max_steps=100, seed=42)
    env.close()

    assert np.isclose(eval_res["mean_reward"], -13.0)
    assert eval_res["success_rate"] == 1.0


def test_frozen_lake_deterministic_convergence() -> None:
    """Valida convergência do agente em FrozenLake-v1 determinístico."""
    env = make_environment("FrozenLake-v1", is_slippery=False)
    agent = QLearningAgent(
        n_states=env.observation_space.n,
        n_actions=env.action_space.n,
        alpha=0.2,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_min=0.01,
        epsilon_decay=0.985,
        seed=42,
    )
    agent.train(env, episodes=500, max_steps=100, seed=42, snapshot_interval=0)
    eval_res = agent.evaluate(env, episodes=5, max_steps=100, seed=42)
    env.close()

    assert np.isclose(eval_res["mean_reward"], 1.0)
    assert eval_res["success_rate"] == 1.0
