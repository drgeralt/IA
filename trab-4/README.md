# Aprendizado por Reforço Tabular com Q-Learning — Ambientes Gymnasium + Streamlit

> **Disciplina:** Inteligência Artificial  
> **Tema:** Algoritmo Q-Learning (*Off-Policy TD Control*) em Ambientes Discretos do Gymnasium  
> **Integrantes da Dupla:** Rhyan Nascimento e Vitória Leal  
> **Vídeo da Apresentação (Máx. 5 minutos):** [apresentacao.mp4](./apresentacao.mp4)  
> **Repositório GitHub:** [https://github.com/drgeralt/IA](https://github.com/drgeralt/IA)

---

## Sumário

1. [Descrição do Problema e Ambientes Suportados](#1-descrição-do-problema-e-ambientes-suportados)
2. [Fundamentação Teórica](#2-fundamentação-teórica)
3. [Interface Web Interativa (Matriz Q ao Vivo)](#3-interface-web-interativa-matriz-q-ao-vivo)
4. [Resultados Experimentais (`CliffWalking-v1`)](#4-resultados-experimentais-cliffwalking-v1)
5. [Instruções de Execução e Testes](#5-instruções-de-execução-e-testes)
6. [Estrutura de Arquivos](#6-estrutura-de-arquivos)

---

## 1. Descrição do Problema e Ambientes Suportados

Este trabalho implementa o algoritmo **Q-Learning tabular** de forma genérica para ambientes discretos da biblioteca **Gymnasium**, com foco principal no clássico problema de planejamento de trajetória com risco de Sutton & Barto (**`CliffWalking`**):

| Ambiente | Estados | Ações | Papel no Trabalho |
| :--- | :---: | :---: | :--- |
| **`CliffWalking-v1`** *(principal)* | 48 (grade $4 \times 12$) | 4 (`Norte`, `Leste`, `Sul`, `Oeste`) | Cenário principal no relatório e `outputs/`. |
| **`FrozenLake-v1`** | 16 (grade $4 \times 4$) | 4 (`Esquerda`, `Baixo`, `Direita`, `Cima`) | Suportado na CLI e Streamlit (`is_slippery` configurável). |
| **`Taxi-v3`** | 500 | 6 (`Sul`, `Norte`, `Leste`, `Oeste`, `Pegar`, `Deixar`) | Demonstra escalabilidade em espaço de estados maior. |

---

## 2. Fundamentação Teórica

O **Q-Learning** é um algoritmo de controle por Diferença Temporal (*Temporal Difference* — TD) *off-policy* que estima a função valor-ação ótima $Q^*(s, a)$ sem necessidade de modelo prévio de transição do ambiente.

A cada transição $(s, a, r, s')$, a Matriz $Q$ é atualizada pela equação de Bellman:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]$$

onde:
- $\alpha \in (0, 1]$ é a **taxa de aprendizado** (*learning rate*);
- $\gamma \in [0, 1]$ é o **fator de desconto** (*discount factor*);
- Quando o estado $s'$ é terminal (`terminated=True`), o termo futuro $\max_{a'} Q(s', a')$ é nulo ($0$).

Para balancear **exploração** (*exploration*) e **explotação** (*exploitation*), utiliza-se a política $\varepsilon$-greedy com decaimento exponencial por episódio:

$$\varepsilon_{t+1} = \max\left(\varepsilon_{\min},\; \varepsilon_t \cdot \text{decay}\right)$$

---

## 3. Interface Web Interativa (Matriz Q ao Vivo)

O arquivo `app.py` disponibiliza uma aplicação web em **Streamlit** com três abas:
1. **Treinamento ao Vivo & Matriz Q:** Exibe a atualização em tempo real da **Matriz Q colorida**, o mapa de valores $V(s) = \max_a Q(s, a)$ com as setas da política $\pi^*(s)$ e a curva de aprendizado.
2. **Simulação do Agente Treinado:** Executa o agente com $\varepsilon = 0$, exibindo passo a passo o estado, a ação escolhida, a recompensa e os valores $Q(s, \cdot)$ naquele estado.
3. **Estudo de Hiperparâmetros ($\alpha \times \gamma$):** Gera heatmap e tabela comparativa ranqueada.

---

## 4. Resultados Experimentais (`CliffWalking-v1`)

Com a configuração padrão ($\alpha = 0,1$, $\gamma = 0,99$, $\varepsilon_0 = 1,0 \to \varepsilon_{\min} = 0,01$, `decay = 0,99`, 500 episódios, `seed = 42`):

- **Recompensa média nos últimos 50 episódios de treino:** `-17,54`
- **Avaliação gulosa ($\varepsilon = 0$):** Recompensa média de **`-13,00 ± 0,00`** em **13,0 passos** (**100,0% de sucesso**), atingindo o caminho ótimo exato de Sutton & Barto rente ao penhasco.

![Curva de Aprendizado](./outputs/learning_curve.png)

![Política Ótima e Mapa V(s)](./outputs/policy_grid.png)

![Heatmap da Matriz Q](./outputs/q_table_heatmap.png)

![Estudo de Hiperparâmetros](./outputs/hyperparameter_study.png)

![Trajetória do Agente Treinado](./outputs/agent_trajectory.gif)

---

## 5. Instruções de Execução e Testes

Execução padrão via CLI (gera gráficos, GIF e estudo $\alpha \times \gamma$):

```bash
cd trab-4
./run.sh
```

Execução da interface interativa Streamlit (Matriz Q ao vivo):

```bash
cd trab-4
./run.sh --ui
```

Execução dos testes unitários (`8 testes`):

```bash
cd trab-4
./venv/bin/pytest -v
```

---

## 6. Estrutura de Arquivos

```text
trab-4/
├── outputs/
│   ├── agent_trajectory.gif
│   ├── hyperparameter_results.csv
│   ├── hyperparameter_study.png
│   ├── learning_curve.png
│   ├── policy_grid.png
│   └── q_table_heatmap.png
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── environment.py
│   ├── experiments.py
│   ├── q_learning.py
│   └── visualization.py
├── tests/
│   ├── __init__.py
│   └── test_q_learning.py
├── app.py
├── main.py
├── pytest.ini
├── requirements.txt
├── run.sh
└── README.md
```
