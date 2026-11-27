"""Interface Web interativa em Streamlit para Q-Learning com Matriz Q ao vivo."""

import time

import numpy as np
import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_ALPHA,
    DEFAULT_EPISODES,
    DEFAULT_EPSILON_DECAY,
    DEFAULT_EPSILON_MIN,
    DEFAULT_EPSILON_START,
    DEFAULT_GAMMA,
    DEFAULT_MAX_STEPS,
    RANDOM_STATE,
    SUPPORTED_ENVS,
)
from src.environment import (
    get_action_arrows,
    get_action_names,
    get_grid_info,
    make_environment,
)
from src.experiments import run_hyperparameter_study
from src.q_learning import QLearningAgent
from src.visualization import (
    plot_hyperparameter_study,
    plot_learning_curve,
    plot_policy_grid,
    plot_q_table_heatmap,
)

st.set_page_config(page_title="Q-Learning Interativo — Trab 4", layout="wide")
st.title("Q-Learning Tabular — Visualizador da Matriz Q e Política Ótima")

with st.sidebar:
    st.header("Configuração do Ambiente e Agente")
    env_name = st.selectbox("Ambiente Gymnasium", SUPPORTED_ENVS, index=0)
    is_slippery = False
    if env_name == "FrozenLake-v1":
        is_slippery = st.checkbox("Superfície Escorregadia (is_slippery)", value=False)

    episodes = st.slider("Episódios de Treino", 50, 2000, DEFAULT_EPISODES, step=50)
    max_steps = st.slider("Passos Máximos / Episódio", 50, 500, DEFAULT_MAX_STEPS, step=25)
    alpha = st.slider("Taxa de Aprendizado (α)", 0.01, 1.0, DEFAULT_ALPHA, step=0.01)
    gamma = st.slider("Fator de Desconto (γ)", 0.10, 0.99, DEFAULT_GAMMA, step=0.01)
    eps_start = st.slider("Epsilon Inicial (ε₀)", 0.10, 1.0, DEFAULT_EPSILON_START, step=0.05)
    eps_min = st.slider("Epsilon Mínimo (ε_min)", 0.00, 0.20, DEFAULT_EPSILON_MIN, step=0.01)
    eps_decay = st.slider("Decaimento de Epsilon", 0.900, 0.999, DEFAULT_EPSILON_DECAY, step=0.001, format="%.3f")
    seed = st.number_input("Seed", min_value=0, max_value=99999, value=RANDOM_STATE, step=1)
    live_interval = st.slider("Atualizar UI a cada N episódios", 10, 200, 50, step=10)

tab1, tab2, tab3 = st.tabs(
    [
        "1. Treinamento ao Vivo & Matriz Q",
        "2. Simulação do Agente Treinado",
        "3. Estudo de Hiperparâmetros (α × γ)",
    ]
)

with tab1:
    if st.button("Iniciar Treinamento ao Vivo", type="primary"):
        env = make_environment(env_name, is_slippery=is_slippery)
        action_names = get_action_names(env_name)
        action_arrows = get_action_arrows(env_name)
        grid_info = get_grid_info(env_name, env)

        agent = QLearningAgent(
            n_states=env.observation_space.n,
            n_actions=env.action_space.n,
            alpha=alpha,
            gamma=gamma,
            epsilon_start=eps_start,
            epsilon_min=eps_min,
            epsilon_decay=eps_decay,
            seed=int(seed),
        )

        progress_bar = st.progress(0)
        metrics_placeholder = st.empty()
        col_q, col_pol = st.columns(2)
        q_placeholder = col_q.empty()
        pol_placeholder = col_pol.empty()
        curve_placeholder = st.empty()

        rewards_acc = []
        eps_acc = []

        def on_episode(ep: int, reward: float, steps: int, eps: float, q_table: np.ndarray) -> None:
            rewards_acc.append(reward)
            eps_acc.append(eps)
            if ep == 1 or ep % live_interval == 0 or ep == episodes:
                progress_bar.progress(ep / episodes)
                avg_tail = float(np.mean(rewards_acc[-25:]))
                metrics_placeholder.info(
                    f"Episódio {ep}/{episodes} | Recompensa: {reward:.1f} | "
                    f"Média (últimos 25): {avg_tail:.2f} | Passos: {steps} | ε: {eps:.3f}"
                )
                q_df = pd.DataFrame(
                    q_table[:48],
                    columns=action_names,
                    index=[f"Estado {i}" for i in range(min(48, q_table.shape[0]))],
                )
                q_placeholder.dataframe(
                    q_df.style.background_gradient(cmap="RdYlGn", axis=None).format("{:.2f}"),
                    height=420,
                )
                if grid_info is not None:
                    fig_pol = plot_policy_grid(q_table, grid_info, action_arrows)
                    pol_placeholder.pyplot(fig_pol)
                else:
                    fig_q = plot_q_table_heatmap(q_table, action_names)
                    pol_placeholder.pyplot(fig_q)

                fig_curve = plot_learning_curve(rewards_acc, eps_acc)
                curve_placeholder.pyplot(fig_curve)
                time.sleep(0.02)

        train_res = agent.train(
            env,
            episodes=episodes,
            max_steps=max_steps,
            seed=int(seed),
            callback=on_episode,
        )
        eval_res = agent.evaluate(env, episodes=10, max_steps=max_steps, seed=int(seed))
        env.close()

        st.session_state["trained_agent"] = agent
        st.session_state["trained_env_name"] = env_name
        st.session_state["trained_slippery"] = is_slippery
        st.session_state["eval_res"] = eval_res
        st.success(
            f"Treinamento concluído! Avaliação (ε=0): Recompensa Média = {eval_res['mean_reward']:.2f} | "
            f"Taxa de Sucesso = {eval_res['success_rate']*100:.1f}%"
        )

with tab2:
    if "trained_agent" not in st.session_state:
        st.warning("Treine um agente na Aba 1 antes de simular a execução.")
    else:
        agent: QLearningAgent = st.session_state["trained_agent"]
        t_env_name = st.session_state["trained_env_name"]
        t_slippery = st.session_state["trained_slippery"]
        action_names = get_action_names(t_env_name)

        if st.button("Executar Episódio Greedy (ε = 0)"):
            env = make_environment(t_env_name, is_slippery=t_slippery)
            sim_res = agent.evaluate(env, episodes=1, max_steps=max_steps, seed=int(seed))
            env.close()

            traj = sim_res["trajectory"]
            st.metric("Recompensa Total", f"{sim_res['mean_reward']:.1f}")
            st.metric("Passos Executados", len(traj))

            rows = []
            for item in traj:
                q_vals = {action_names[i]: round(float(item["q_values"][i]), 3) for i in range(len(action_names))}
                rows.append(
                    {
                        "Passo": item["step"],
                        "Estado": item["state"],
                        "Ação Escolhida": action_names[item["action"]],
                        "Recompensa": item["reward"],
                        "Próximo Estado": item["next_state"],
                        **q_vals,
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

with tab3:
    if st.button("Executar Estudo de Hiperparâmetros (α × γ)"):
        with st.spinner("Executando varredura α × γ..."):
            exp_df = run_hyperparameter_study(
                env_name,
                is_slippery=is_slippery,
                episodes=min(episodes, 400),
                max_steps=max_steps,
                epsilon_start=eps_start,
                epsilon_min=eps_min,
                epsilon_decay=eps_decay,
                seed=int(seed),
            )
        fig_hp = plot_hyperparameter_study(exp_df)
        st.pyplot(fig_hp)
        st.dataframe(exp_df, use_container_width=True)
