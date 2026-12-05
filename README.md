# Dedo Verde (`agent-dedoverde`)

Uma estufa com dois canteiros (milho e feijão), simulada como ambiente Gymnasium, em que um agente DQN controla irrigação, aquecimento e ventilação com um tanque de água que só enche com chuva. Comparamos o DQN com um termostato (regra fixa) nos mesmos 100 climas de teste.

Trabalho da disciplina GBC063 – Inteligência Artificial (Faculdade de Computação, UFU).

**Página animada:** https://gabrielhca.github.io/agent-dedoverde/estufa/ — três secas de teste (16, 19 e 21 dias), hora a hora, com duas regras fixas (termostato e no limite) e seis agentes (DQN, PPO de 36 ações e PPO fatorado, cada um nas versões 1 e 2), com tema claro e escuro.

## Como rodar

Os notebooks rodam no **Google Colab**. A primeira célula de cada um clona este repositório e instala as bibliotecas.

O projeto tem duas versões da modelagem, e as duas ficam guardadas:

| | Versão 1 | Versão 2 |
|---|---|---|
| Ambiente | `EstufaEnv()` (`CONFIG`) | `EstufaEnv(cfg=CONFIG_V2)` |
| Morte de uma cultura | −100 | −360 (uma safra inteira) |
| Dia 30 | truncamento | colheita (fim real) |
| Entradas | 11 | 12 (mais o calendário) |
| γ | 0,99 | 0,999 |
| Linhas de base | aleatória, termostato | mais no limite e racionamento |

A versão 2 corrige dois problemas da primeira sem mudar clima, física, tanque nem ações: a recompensa pagava conforto até a plantas que iam morrer, e o γ = 0,99 só enxergava ~4 dias à frente, contra secas de mais de 20 dias.

Abra os notebooks nesta ordem:

1. `notebooks/01_modelagem.ipynb`: o simulador (parâmetros, clima, ambiente) e as linhas de base (aleatória e termostato).
2. `notebooks/dqn/02_dqn_v1.ipynb`: DQN da versão 1. Treino, curva de aprendizado, comparação com as linhas de base e o episódio de seca. Salva e carrega o modelo no Google Drive (`MyDrive/dedoverde/1000k_s4242`). Se o modelo já estiver lá, ele é carregado em vez de treinar de novo.
3. `notebooks/03_visualizacao.ipynb`: gera o episódio de seca hora a hora e monta a página animada (versão 1).
4. `notebooks/ppo/04_ppo_v1.ipynb`: PPO da versão 1, escrito em PyTorch a partir do notebook `4_ppo` da disciplina. Tem um teste rápido opcional (20 480 passos, `RODAR_TESTE`) e o treino de 3 milhões de passos (semente 4242), em CPU. Salva no Drive em `MyDrive/dedoverde/ppo` (`ppo_final.pt`, `episodios.csv`, `atualizacoes.csv`, `hiper.json`); se o modelo já estiver lá, carrega em vez de treinar. No fim compara aleatória, termostato, DQN (lido de `MyDrive/dedoverde/1000k_s4242`) e PPO nos 100 climas de teste, desenha a curva de aprendizado DQN × PPO e o episódio de seca do PPO.
5. `notebooks/dqn/02_dqn_v2.ipynb`: DQN da versão 2, com os mesmos hiperparâmetros da v1 exceto γ = 0,999. Salva no Drive em `MyDrive/dedoverde/v2/dqn_1000k_s4242`.
6. `notebooks/ppo/04_ppo_v2.ipynb`: PPO da versão 2 (γ = 0,999, recompensa × 0,002). Salva no Drive em `MyDrive/dedoverde/v2/ppo` e compara com o DQN v2, por isso rode o `02_dqn_v2` antes.
7. `notebooks/ppo/04_ppo_v2_fatorado.ipynb`: o PPO da versão 2 com ator fatorado. O ambiente e os hiperparâmetros são os mesmos do `04_ppo_v2`; só o ator muda: em vez de 36 saídas, quatro distribuições (irriga milho, irriga caupi, aquecimento, ventilação), e a política gulosa pega o argmax de cada uma. Salva no Drive em `MyDrive/dedoverde/v2/ppo_fatorado` e compara com o DQN v2 e com o PPO v2 não fatorado, por isso rode o `02_dqn_v2` e o `04_ppo_v2` antes.
8. `notebooks/ppo/04_ppo_v1_fatorado.ipynb`: a mesma troca de ator na versão 1. O ambiente e os hiperparâmetros são os mesmos do `04_ppo_v1`. Salva no Drive em `MyDrive/dedoverde/ppo_fatorado` e compara com o DQN v1 e com o PPO v1 não fatorado, por isso rode o `02_dqn_v1` e o `04_ppo_v1` antes.

Os notebooks da versão 2 e o `04_ppo_v1_fatorado` medem também a **colheita**: média entre as culturas de (viva no dia 30) × (conforto médio no mês), de 0 a 1.

Colheita nos 100 climas de teste (entre parênteses, em quantos climas as duas culturas chegam vivas ao dia 30), com a política gulosa de cada agente:

| | versão 1 | versão 2 |
|---|---|---|
| DQN | 0,509 (46) | 0,543 (75) |
| PPO, 36 ações | 0,671 (82) | 0,541 (89) |
| PPO fatorado | **0,709** (80) | 0,679 (80) |

As regras fixas, para comparar: racionamento 0,755 (90), termostato 0,662 (68), no limite 0,209 (96).

O estudo que levou à versão 2 (como cada recompensa candidata ordena as políticas fixas) é reproduzido por `python scripts/medir_recompensas.py`.

Para gerar o episódio e a página na sua máquina (em CPU, sem GPU):

```bash
uv venv
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install gymnasium stable-baselines3 matplotlib
uv run python scripts/gerar_episodios.py   # -> resultados/episodios/episodios.json (uns minutos: roda também os 100 climas de teste)
uv run python scripts/montar_pagina.py     # -> docs/estufa/index.html
```

Para ver a página localmente, abra `docs/estufa/index.html` no navegador.

## Estrutura

```text
agent-dedoverde/
├── estufa.py                  # ambiente EstufaEnv (CONFIG e CONFIG_V2), clima e políticas de base
├── notebooks/
│   ├── 01_modelagem.ipynb     # simulador e linhas de base
│   ├── 03_visualizacao.ipynb  # episódio de seca e página animada
│   ├── dqn/
│   │   ├── 02_dqn_v1.ipynb
│   │   └── 02_dqn_v2.ipynb
│   └── ppo/
│       ├── 04_ppo_v1.ipynb
│       ├── 04_ppo_v1_fatorado.ipynb   # PPO v1 com ator fatorado (4 cabeças)
│       ├── 04_ppo_v2.ipynb
│       └── 04_ppo_v2_fatorado.ipynb   # PPO v2 com ator fatorado (4 cabeças)
├── scripts/
│   ├── gerar_episodios.py     # roda 3 secas (22: 16 dias, 59: 19 dias, 1: 21 dias) com as políticas da página e grava o JSON
│   ├── montar_pagina.py       # põe o JSON dentro do modelo da página
│   └── medir_recompensas.py   # estudo das recompensas candidatas (origem da versão 2)
├── resultados/
│   ├── 1000k_s4242/           # DQN v1: 1 milhão de passos, semente 4242
│   ├── ppo/                   # PPO v1, semente 4242
│   ├── ppo_fatorado/          # PPO v1 com ator fatorado, semente 4242
│   ├── v2/                    # versão 2 (dqn_1000k_s4242/, ppo/, ppo_fatorado/)
│   └── episodios/             # os 3 climas hora a hora, todas as políticas (JSON)
├── web/
│   └── estufa_modelo.html     # modelo da página, com o marcador __DADOS__
└── docs/
    ├── project.md             # escopo e modelagem do MDP
    ├── slide1.pdf             # 1ª apresentação
    └── estufa/index.html      # página animada (gerada)
```

## Resultados

Os resultados da versão 1 do DQN estão em `resultados/1000k_s4242/` (os do PPO v1, em `resultados/ppo/`). Os da versão 2 vão para `resultados/v2/` depois do treino. A pasta do DQN v1 tem:

- `dqn_final.zip`: o modelo do fim do treino (stable-baselines3);
- `hiper.json`: hiperparâmetros, número de passos, semente e tempo de treino;
- `treino.monitor.csv` e `curva_aprendizado.png`: retorno e duração de cada episódio de treino;
- `comparacao.csv`: retorno, água e sobrevivência de cada política em cada um dos 100 climas de teste (sementes 0–99).

Resumo da comparação da versão 1 (100 climas de teste):

| Política | Retorno médio | Água (L) | Milho sobrevive | Feijão sobrevive |
|---|---|---|---|---|
| Aleatória | −203,0 | 224 | 0% | 0% |
| Termostato | 424,7 | 2704 | 68% | 75% |
| DQN | 329,6 | 2652 | 46% | 68% |

O DQN aprendeu (saiu do nível da política aleatória), mas não superou o termostato.

## Tecnologias

- Python, NumPy, pandas e Matplotlib
- Gymnasium (ambiente)
- stable-baselines3 e PyTorch (DQN)
- Google Colab e Google Drive (treino)
- HTML, CSS e JavaScript (página animada)

## O que aprendi

- Modelar um problema como MDP muda tudo o que vem depois. Na primeira versão, uma planta viva mas fora da faixa rendia menos que uma planta morta, então o agente podia "preferir" deixá-la morrer. Tive que repensar a recompensa para que viver sempre valesse mais.
- O estado precisa ter tudo o que o agente usa para decidir. Um contador de "horas sob estresse" escondido quebraria a hipótese de Markov, por isso a morte é instantânea.
- Treinar um DQN não garante resultado melhor que uma regra simples. O termostato continuou ganhando, e entender o porquê foi tão importante quanto treinar.
- Para comparar políticas de forma justa, todas precisam enfrentar os mesmos climas (mesmas sementes), e os climas de teste não podem ser usados no treino.
- Separar o código do simulador (`estufa.py`) dos notebooks facilitou reaproveitar o mesmo ambiente no treino, na avaliação e na geração da página.
