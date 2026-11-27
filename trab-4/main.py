"""Ponto de entrada CLI para o agente Q-Learning em ambientes Gymnasium (trab-4)."""

import argparse

import numpy as np

from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_ENV,
    DEFAULT_EPISODES,
    DEFAULT_EPSILON_DECAY,
    DEFAULT_EPSILON_MIN,
    DEFAULT_EPSILON_START,
    DEFAULT_GAMMA,
    DEFAULT_MAX_STEPS,
    OUTPUT_DIR,
    RANDOM_STATE,
    SUPPORTED_ENVS,
)
from src.environment import (
    canonical_env_name,
    get_action_arrows,
    get_action_names,
    get_grid_info,
    make_environment,
    resolve_env_id,
)
from src.experiments import run_hyperparameter_study
from src.q_learning import QLearningAgent
from src.visualization import (
    plot_hyperparameter_study,
    plot_learning_curve,
    plot_policy_grid,
    plot_q_table_heatmap,
    render_grid_trajectory_gif,
)


def parse_args() -> argparse.Namespace:
    """Lê parâmetros de execução via linha de comando."""
    parser = argparse.ArgumentParser(
        description="Treinamento e avaliação de Q-Learning tabular em ambientes Gymnasium."
    )
    parser.add_argument(
        "--env",
        type=str,
        default=DEFAULT_ENV,
        choices=list(SUPPORTED_ENVS),
        help="Ambiente Gymnasium discreto.",
    )
    parser.add_argument("--slippery", action="store_true", help="Ativa modo escorregadio no FrozenLake-v1.")
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES, help="Número de episódios de treino.")
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS, help="Máximo de passos por episódio.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="Taxa de aprendizado (α).")
    parser.add_argument("--gamma", type=float, default=DEFAULT_GAMMA, help="Fator de desconto (γ).")
    parser.add_argument("--epsilon-start", type=float, default=DEFAULT_EPSILON_START, help="Epsilon inicial.")
    parser.add_argument("--epsilon-min", type=float, default=DEFAULT_EPSILON_MIN, help="Epsilon mínimo.")
    parser.add_argument("--epsilon-decay", type=float, default=DEFAULT_EPSILON_DECAY, help="Decaimento de epsilon.")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Semente aleatória.")
    parser.add_argument("--skip-experiments", action="store_true", help="Pula estudo de hiperparâmetros (α × γ).")
    return parser.parse_args()


def main() -> None:
    """Executa treino, avaliação, geração de gráficos, GIF e estudo α × γ."""
    args = parse_args()
    canonical_env = canonical_env_name(args.env)
    env_id = resolve_env_id(canonical_env)

    print("=" * 72)
    print(f"TRABALHO 4 — Q-LEARNING TABULAR ({env_id})")
    print("=" * 72)

    env = make_environment(canonical_env, is_slippery=args.slippery)
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    action_names = get_action_names(canonical_env)
    action_arrows = get_action_arrows(canonical_env)
    grid_info = get_grid_info(canonical_env, env)

    print(
        f"[Ambiente] {env_id} | Estados: {n_states} | Ações: {n_actions} | "
        f"α={args.alpha}, γ={args.gamma}, ε={args.epsilon_start}->{args.epsilon_min} (decay={args.epsilon_decay})"
    )

    agent = QLearningAgent(
        n_states=n_states,
        n_actions=n_actions,
        alpha=args.alpha,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_min=args.epsilon_min,
        epsilon_decay=args.epsilon_decay,
        seed=args.seed,
    )

    train_res = agent.train(env, episodes=args.episodes, max_steps=args.max_steps, seed=args.seed)
    eval_res = agent.evaluate(env, episodes=10, max_steps=args.max_steps, seed=args.seed)
    env.close()

    tail = min(50, len(train_res["rewards"]))
    print(f"\n[Treino] Média últimos {tail} episódios: {np.mean(train_res['rewards'][-tail:]):.2f}")
    print(
        f"[Avaliação ε=0] Recompensa Média: {eval_res['mean_reward']:.2f} +/- {eval_res['std_reward']:.2f} | "
        f"Passos Médios: {eval_res['mean_steps']:.1f} | Taxa de Sucesso: {eval_res['success_rate']*100:.1f}%"
    )

    plot_learning_curve(train_res["rewards"], train_res["epsilons"], OUTPUT_DIR / "learning_curve.png")
    plot_q_table_heatmap(agent.q_table, action_names, OUTPUT_DIR / "q_table_heatmap.png")

    if grid_info is not None:
        plot_policy_grid(agent.q_table, grid_info, action_arrows, OUTPUT_DIR / "policy_grid.png")
        if eval_res["trajectory"]:
            render_grid_trajectory_gif(
                eval_res["trajectory"],
                grid_info,
                action_names,
                OUTPUT_DIR / "agent_trajectory.gif",
            )

    if not args.skip_experiments:
        print("\n--- Estudo Sistemático de Hiperparâmetros (α × γ) ---")
        exp_df = run_hyperparameter_study(
            canonical_env,
            is_slippery=args.slippery,
            episodes=args.episodes,
            max_steps=args.max_steps,
            epsilon_start=args.epsilon_start,
            epsilon_min=args.epsilon_min,
            epsilon_decay=args.epsilon_decay,
            seed=args.seed,
        )
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        exp_df.to_csv(OUTPUT_DIR / "hyperparameter_results.csv", index=False)
        plot_hyperparameter_study(exp_df, OUTPUT_DIR / "hyperparameter_study.png")
        print(exp_df.head(8).to_string(index=False))

    print(f"\nArtefatos e gráficos salvos em: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
