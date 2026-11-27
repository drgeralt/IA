# Rede Neural Perceptron de Múltiplas Camadas (MLP) — Classificação de Câncer de Mama (UCI)

> **Disciplina:** Inteligência Artificial  
> **Tema:** Treinamento e Validação de Rede Neural MLP (*Multi-Layer Perceptron*) com Scikit-Learn  
> **Integrantes da Dupla:** Rhyan Nascimento e Vitória Leal  
> **Vídeo da Apresentação (Máx. 5 minutos):** [apresentacao.mp4](./apresentacao.mp4)  
> **Repositório GitHub:** [https://github.com/drgeralt/IA](https://github.com/drgeralt/IA)

---

## Sumário

1. [Descrição do Problema e Base de Dados](#1-descrição-do-problema-e-base-de-dados)
2. [Fundamentação Teórica](#2-fundamentação-teórica)
3. [Metodologia, Prevenção de Data Leakage e Arquitetura](#3-metodologia-prevenção-de-data-leakage-e-arquitetura)
4. [Resultados e Análise Crítica](#4-resultados-e-análise-crítica)
5. [Instruções de Execução e Testes](#5-instruções-de-execução-e-testes)
6. [Estrutura de Arquivos](#6-estrutura-de-arquivos)

---

## 1. Descrição do Problema e Base de Dados

Este trabalho implementa uma **Rede Neural Perceptron de Múltiplas Camadas (MLP)** para resolver um problema de **classificação binária** médica utilizando a base **Breast Cancer Wisconsin (Diagnostic) Dataset**, disponível no **UCI Machine Learning Repository** (e carregada via `sklearn.datasets.load_breast_cancer`, com cópia exportada em `data/breast_cancer_uci.csv`).

- **Total de instâncias:** 569 amostras (0 valores ausentes).
- **Atributos preditivos:** 30 características numéricas contínuas extraídas de imagens digitalizadas de punção aspirativa por agulha fina (PAAF) de massas mamárias (média, erro padrão e pior valor de 10 propriedades morfológicas: raio, textura, perímetro, área, suavidade, compacidade, concavidade, pontos côncavos, simetria e dimensão fractal).
- **Distribuição das classes:**
  - `0 — Maligno`: **212 amostras (37,3%)**
  - `1 — Benigno`: **357 amostras (62,7%)**

Do ponto de vista clínico, erros têm pesos distintos: um **Falso Negativo clínico** (tumor maligno classificado como benigno) pode atrasar um tratamento crítico, tornando a análise conjunta de **Recall (Sensibilidade)**, **Precisão**, **F1-Score** e **Matriz de Confusão** indispensável.

---

## 2. Fundamentação Teórica

Uma MLP é uma rede neural *feedforward* composta por uma camada de entrada, uma ou mais camadas ocultas e uma camada de saída. Cada neurônio $j$ da camada $l$ computa uma combinação linear seguida de uma função de ativação não-linear $\phi(\cdot)$:

$$z_j^{(l)} = \sum_{i} w_{ij}^{(l)} a_i^{(l-1)} + b_j^{(l)}, \qquad a_j^{(l)} = \phi\left(z_j^{(l)}\right)$$

O treinamento minimiza a função de perda *Binary Cross-Entropy* com regularização $L_2$ (parâmetro $\alpha$):

$$\mathcal{L}(W, b) = -\frac{1}{N}\sum_{n=1}^{N}\left[y_n \log \hat{y}_n + (1 - y_n)\log(1 - \hat{y}_n)\right] + \frac{\alpha}{2}\|W\|_2^2$$

Os pesos são ajustados iterativamente por **Backpropagation** utilizando o otimizador estocástico **Adam**.

---

## 3. Metodologia, Prevenção de Data Leakage e Arquitetura

Todo o pré-processamento é encapsulado em um `sklearn.pipeline.Pipeline` com `StandardScaler` + `MLPClassifier` (`hidden_layer_sizes=(64, 32)`, `activation="relu"`, `alpha=0.001`, `solver="adam"`, `max_iter=500`, `random_state=42`). Isso garante que média e desvio padrão da padronização sejam calculados **exclusivamente** sobre os dados de treino.

Foram aplicadas duas estratégias complementares de validação:
1. **Hold-out Estratificado (`80% treino / 20% teste`, `stratify=y`):** 455 amostras de treino e 114 de teste.
2. **Validação Cruzada Estratificada ($k = 5$ folds — `StratifiedKFold`):** Avalia estabilidade estatística (média $\pm$ desvio padrão).

---

## 4. Resultados e Análise Crítica

### 4.1 Avaliação Hold-out Estratificado (80/20)

A rede convergiu em **164 épocas**, alcançando:

| Escopo | Precisão | Recall | F1-Score | Suporte |
| :--- | :---: | :---: | :---: | :---: |
| **Maligno (0)** | 0,9318 | 0,9762 | 0,9535 | 42 |
| **Benigno (1)** | 0,9857 | 0,9583 | 0,9718 | 72 |
| **Média Macro** | 0,9588 | 0,9673 | 0,9627 | 114 |
| **Média Ponderada** | 0,9659 | 0,9649 | 0,9651 | 114 |

- **Acurácia Global:** **96,49%** (`0,9649`)
- **ROC-AUC:** **0,9937**
- **Matriz de Confusão:** `[[41, 1], [3, 69]]` — Apenas **1** tumor maligno foi classificado como benigno (Recall de **97,62%** para a classe Maligno) e **3** tumores benignos foram classificados como malignos.

![Matriz de Confusão](./outputs/confusion_matrix.png)

![Curva de Perda](./outputs/loss_curve.png)

![Curva ROC](./outputs/roc_curve.png)

### 4.2 Validação Cruzada Estratificada ($k = 5$)

| Métrica | Média $\pm$ Desvio Padrão | Mínimo | Máximo |
| :--- | :---: | :---: | :---: |
| **Acurácia** | $0,9754 \pm 0,0144$ | 0,9561 | 0,9912 |
| **Precisão (Macro)** | $0,9773 \pm 0,0102$ | 0,9671 | 0,9886 |
| **Recall (Macro)** | $0,9709 \pm 0,0211$ | 0,9419 | 0,9930 |
| **F1-Score (Macro)** | $0,9734 \pm 0,0158$ | 0,9521 | 0,9907 |
| **ROC-AUC** | $0,9959 \pm 0,0064$ | 0,9848 | 1,0000 |

![Estabilidade 5-Fold](./outputs/cv_metrics_boxplot.png)

### 4.3 Comparação de Arquiteturas e Ativações

Foram avaliadas topologias `(16,)`, `(32,)`, `(64, 32)` e `(100, 50)` com ativações `relu`, `tanh` e `logistic`, além de variação de regularização $L_2$ ($\alpha \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$). Todas mantiveram F1-Macro médio acima de `0,97`, com destaque para `(16,)` com `logistic` (`0,9754 ± 0,0110`) e `(100, 50)` com `relu` (`0,9753 ± 0,0160`).

![Comparação de Arquiteturas](./outputs/architecture_comparison.png)

---

## 5. Instruções de Execução e Testes

```bash
cd trab-3
./run.sh
```

Para executar a suíte de testes unitários (`6 testes`):

```bash
cd trab-3
./venv/bin/pytest -v
```

---

## 6. Estrutura de Arquivos

```text
trab-3/
├── data/breast_cancer_uci.csv
├── outputs/
│   ├── architecture_comparison.png
│   ├── architecture_experiments.csv
│   ├── confusion_matrix.png
│   ├── cv_metrics_boxplot.png
│   ├── cv_metrics_summary.csv
│   ├── holdout_metrics.csv
│   ├── loss_curve.png
│   └── roc_curve.png
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── experiments.py
│   ├── mlp_pipeline.py
│   └── visualization.py
├── tests/
│   ├── __init__.py
│   └── test_mlp.py
├── main.py
├── pytest.ini
├── requirements.txt
├── run.sh
└── README.md
```
