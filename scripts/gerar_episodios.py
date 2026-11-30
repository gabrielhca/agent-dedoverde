"""Gera os episódios hora a hora da página animada: três climas de teste, todas as políticas.

Climas (sementes do teste, 0–99):
  1  — ruim: a seca de 21 dias (chove perto do dia 3 e só volta no dia 24);
  22 — médio: chuva perto da mediana dos 100 climas, com uma estiagem longa no meio;
  36 — otimista: o clima mais chuvoso do teste.

Políticas:
  regras fixas (ambiente v2): termostato, racionamento, no limite;
  versão 1 (ambiente v1): DQN v1, PPO v1 (guloso e sorteando);
  versão 2 (ambiente v2): DQN v2, PPO v2 (guloso e sorteando), PPO fatorado (guloso e sorteando).

Clima, física, tanque e ações são iguais nas duas versões: a mesma semente dá o mesmo
clima. Muda a recompensa (morte −100 na v1, −360 na v2), então retorno só se compara
dentro da mesma versão. A colheita (viva no dia 30 × conforto médio) vale para todas.

Para cada agente guarda também o que a rede "pensa" antes de cada decisão:
  DQN          -> as 5 ações de maior Q (e o menor Q das 36);
  PPO          -> as 5 ações de maior probabilidade no ator;
  PPO fatorado -> as quatro distribuições (irriga milho, irriga caupi, aquecimento, ventilação).

Grava também o resumo de cada política nos 100 climas de teste (sementes 0–99).

Uso (na raiz do repositório, em CPU):
    python scripts/gerar_episodios.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import DQN

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from estufa import (  # noqa: E402
    CONFIG,
    CONFIG_V2,
    EstufaEnv,
    colheita,
    politica_limite,
    politica_racionamento,
    politica_termostato,
)

CLIMAS = [
    (1, "ruim", "Seca de 21 dias",
     "Chove perto do dia 3 e só volta a chover no dia 24. Nenhuma política, nem as regras fixas, "
     "chega à colheita com as duas culturas."),
    (22, "médio", "Clima médio",
     "Chuva perto da mediana dos 100 climas de teste, mas com uma estiagem longa no meio do mês. "
     "Quem gasta água sem olhar o tanque perde as plantas; quem raciona chega à colheita."),
    (36, "otimista", "Mês chuvoso",
     "O clima mais chuvoso do teste: o tanque quase nunca esvazia. Aqui quase todas as políticas colhem."),
]
N_TESTE = 100
SEMENTE_SORTEIO = 0  # a mesma dos notebooks de PPO
ARQ_SAIDA = RAIZ / "resultados" / "episodios" / "episodios.json"

COLS = [
    "t", "T_in", "T_ext", "M_milho", "M_caupi", "tanque", "viva_milho", "viva_caupi",
    "sol", "chuva", "prev", "irr_milho", "irr_caupi", "aquec", "vent", "r", "G",
]


# ---------- redes do PPO (as mesmas dos notebooks 04_ppo_*) ----------
def _mlp(n_obs, n_saida):
    return nn.Sequential(nn.Linear(n_obs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                         nn.Linear(64, n_saida))


class Agente(nn.Module):
    def __init__(self, n_obs, n_saida):
        super().__init__()
        self.critic = _mlp(n_obs, 1)
        self.actor = _mlp(n_obs, n_saida)


PARTES = (2, 2, 3, 3)  # irriga milho, irriga caupi, aquecimento, ventilação


def carregar_ppo(pasta, n_obs, n_saida):
    ag = Agente(n_obs, n_saida)
    ag.load_state_dict(torch.load(RAIZ / "resultados" / pasta / "ppo_final.pt", map_location="cpu"))
    return ag.eval()


# ---------- políticas que também devolvem o que a rede "pensa" ----------
def pol_regra(regra):
    def pol(env, obs, info):
        return regra(env, obs, info), None
    return pol


def pol_dqn(modelo):
    def pol(env, obs, info):
        with torch.no_grad():
            q = modelo.q_net(torch.as_tensor(obs).unsqueeze(0)).squeeze(0).numpy()
        a = int(modelo.predict(obs, deterministic=True)[0])
        assert int(q.argmax()) == a, f"argmax Q = {int(q.argmax())}, predict = {a}"
        return a, top5(q)
    return pol


def pol_ppo(agente, sorteando=False):
    g = torch.Generator().manual_seed(SEMENTE_SORTEIO)

    def pol(env, obs, info):
        with torch.no_grad():
            p = torch.softmax(agente.actor(torch.as_tensor(obs)), dim=-1)
        a = int(torch.multinomial(p, 1, generator=g)) if sorteando else int(p.argmax())
        return a, top5(p.numpy())
    pol.reiniciar = lambda: g.manual_seed(SEMENTE_SORTEIO)
    return pol


def pol_fatorado(agente, sorteando=False):
    g = torch.Generator().manual_seed(SEMENTE_SORTEIO)

    def pol(env, obs, info):
        with torch.no_grad():
            logits = torch.split(agente.actor(torch.as_tensor(obs)), PARTES, dim=-1)
        ps = [torch.softmax(x, dim=-1) for x in logits]
        if sorteando:
            partes = [int(torch.multinomial(p, 1, generator=g)) for p in ps]
        else:
            partes = [int(p.argmax()) for p in ps]
        a = env.codificar(partes[:2], partes[2], partes[3])
        cabecas = [float(ps[0][1]), float(ps[1][1])] + [float(x) for x in ps[2]] + [float(x) for x in ps[3]]
        return a, [round(x, 3) for x in cabecas]
    pol.reiniciar = lambda: g.manual_seed(SEMENTE_SORTEIO)
    return pol


def top5(x):
    """[menor valor, a1, x1, ..., a5, x5]: as 5 ações de maior valor, da maior para a menor."""
    ordem = np.argsort(-x)[:5]
    out = [round(float(x.min()), 4)]
    for a in ordem:
        out += [int(a), round(float(x[a]), 4)]
    return out


# ---------- rodar ----------
def rodar_episodio(env, pol, seed):
    obs, info = env.reset(seed=seed)
    linhas, pensa, mortes = [], [], []
    G, done = 0.0, False
    while not done:
        a, p = pol(env, obs, info)
        if p is not None:
            pensa.append(p)
        obs, r, term, trunc, info = env.step(a)
        G += r
        done = term or trunc
        irr, aquec, vent = env.decodificar(a)
        linhas.append([
            info["t"], round(info["T_in"], 2), round(info["T_ext"], 2),
            round(float(info["M"][0]), 2), round(float(info["M"][1]), 2), round(info["tanque"], 1),
            int(info["viva"][0]), int(info["viva"][1]), round(info["sol"], 3), round(info["chuva"], 2),
            round(float(info["prev"]), 3), irr[0], irr[1], aquec, vent, round(r, 4), round(G, 3),
        ])
        mortes += [[k, round(info["t"] / 24, 1)] for k, c in enumerate(env.culturas) if c["nome"] in info["mortes"]]
    res = dict(retorno=round(G, 1), agua=round(info["agua_gasta"]), colheita=round(colheita(info, env), 3),
               vivas=[int(x) for x in info["viva"]], mortes=mortes)
    return linhas, (pensa or None), res


def resumo_teste(env, pol):
    """As mesmas métricas dos notebooks, nos 100 climas de teste."""
    if hasattr(pol, "reiniciar"):
        pol.reiniciar()  # um gerador só para os 100 climas, como nos notebooks
    col, duas, nenhuma, agua, ret = [], 0, 0, [], []
    for s in range(N_TESTE):
        obs, info = env.reset(seed=s)
        G, done = 0.0, False
        while not done:
            a, _ = pol(env, obs, info)
            obs, r, term, trunc, info = env.step(a)
            G += r
            done = term or trunc
        col.append(colheita(info, env))
        duas += int(info["viva"].all())
        nenhuma += int(not info["viva"].any())
        agua.append(info["agua_gasta"])
        ret.append(G)
    return dict(colheita=round(float(np.mean(col)), 3), duas=duas, nenhuma=nenhuma,
                agua=round(float(np.mean(agua))), retorno=round(float(np.mean(ret)), 1))


def main():
    env1, env2 = EstufaEnv(cfg=CONFIG), EstufaEnv(cfg=CONFIG_V2)
    n1, n2 = env1.observation_space.shape[0], env2.observation_space.shape[0]
    dqn1 = DQN.load(RAIZ / "resultados" / "1000k_s4242" / "dqn_final.zip", device="cpu")
    dqn2 = DQN.load(RAIZ / "resultados" / "v2" / "dqn_1000k_s4242" / "dqn_final.zip", device="cpu")
    ppo1 = carregar_ppo("ppo_1000k_s4242", n1, 36)
    ppo2 = carregar_ppo("v2/ppo_1000k_s4242", n2, 36)
    fat = carregar_ppo("v2/ppo_fatorado_1000k_s4242", n2, sum(PARTES))

    GULOSO = "Guloso: sempre a ação mais provável do ator (argmax)."
    SORT = f"Sorteando: a ação sai da distribuição do ator, como no treino (sorteio com semente {SEMENTE_SORTEIO})."
    # (id, nome, grupo, versão, modo, tipo do que a rede pensa, descrição, ambiente, política)
    politicas = [
        ("termostato", "Termostato", "regras", 2, None, None,
         "Regra fixa: mira 26 °C e rega quando a umidade chega perto do limite de baixo da faixa ideal. "
         "Não olha o tanque nem a previsão.", env2, pol_regra(politica_termostato)),
        ("racionamento", "Racionamento", "regras", 2, None, None,
         "Regra fixa: rega com conforto (como o termostato) quando o tanque passa de 700 L ou a previsão "
         "passa de 0,5; senão, rega só no limite. Usa só o que o agente vê.", env2, pol_regra(politica_racionamento)),
        ("limite", "No limite", "regras", 2, None, None,
         "Regra fixa: rega só quando a umidade chega a 4 pontos da borda crítica. Gasta pouca água, "
         "mas deixa as plantas em estresse quase o tempo todo.", env2, pol_regra(politica_limite)),
        ("dqn1", "DQN", "v1", 1, None, "q",
         "DQN da versão 1 (1 milhão de passos, γ = 0,99, morte −100). Escolhe sempre a ação de maior Q.",
         env1, pol_dqn(dqn1)),
        ("ppo1", "PPO", "v1", 1, "guloso", "p", "PPO da versão 1 (36 ações, γ = 0,99). " + GULOSO,
         env1, pol_ppo(ppo1)),
        ("ppo1s", "PPO", "v1", 1, "sorteando", "p", "PPO da versão 1 (36 ações, γ = 0,99). " + SORT,
         env1, pol_ppo(ppo1, True)),
        ("dqn2", "DQN", "v2", 2, None, "q",
         "DQN da versão 2 (γ = 0,999, morte −360, colheita no dia 30, calendário). Escolhe sempre a ação de maior Q.",
         env2, pol_dqn(dqn2)),
        ("ppo2", "PPO", "v2", 2, "guloso", "p", "PPO da versão 2 (36 ações, γ = 0,999). " + GULOSO,
         env2, pol_ppo(ppo2)),
        ("ppo2s", "PPO", "v2", 2, "sorteando", "p", "PPO da versão 2 (36 ações, γ = 0,999). " + SORT,
         env2, pol_ppo(ppo2, True)),
        ("fat", "PPO fatorado", "v2", 2, "guloso", "pf",
         "PPO da versão 2 com ator fatorado: quatro decisões separadas em vez de 36 pacotes. "
         "Guloso: o argmax de cada uma.", env2, pol_fatorado(fat)),
        ("fats", "PPO fatorado", "v2", 2, "sorteando", "pf",
         "PPO da versão 2 com ator fatorado: quatro decisões separadas em vez de 36 pacotes. " + SORT,
         env2, pol_fatorado(fat, True)),
    ]

    climas = []
    for seed, nivel, titulo, desc in CLIMAS:
        env2.reset(seed=seed)
        chuva = env2.clima["chuva"][:720]
        seca, maior = 0, 0
        for c in chuva:
            seca = 0 if c > 0 else seca + 1
            maior = max(maior, seca)
        eps = []
        print(f"\nclima {seed} ({nivel}): chuva {chuva.sum():.0f} mm, maior estiagem {maior / 24:.1f} dias")
        for pid, *_meta, env, pol in politicas:
            if hasattr(pol, "reiniciar"):
                pol.reiniciar()
            linhas, pensa, res = rodar_episodio(env, pol, seed)
            eps.append(dict(id=pid, h=linhas, pensa=pensa, res=res))
            mortes = ", ".join(f"{env.culturas[k]['nome']} no dia {d}" for k, d in res["mortes"]) or "nenhuma"
            print(f"  {pid:13s} colheita {res['colheita']:.3f} | retorno {res['retorno']:7.1f} | "
                  f"água {res['agua']:5d} L | mortes: {mortes}")
        climas.append(dict(seed=seed, nivel=nivel, titulo=titulo, desc=desc,
                           chuva=round(float(chuva.sum())), estiagem=round(maior / 24, 1), eps=eps))

    print("\nnos 100 climas de teste:")
    meta = []
    for pid, nome, grupo, versao, modo, tipo, desc, env, pol in politicas:
        r = resumo_teste(env, pol)
        print(f"  {pid:13s} colheita {r['colheita']:.3f} | as duas vivas {r['duas']:3d} | "
              f"nenhuma {r['nenhuma']:3d} | água {r['agua']:5d} L | retorno {r['retorno']:7.1f}")
        meta.append(dict(id=pid, nome=nome, grupo=grupo, versao=versao, modo=modo, tipo=tipo,
                         desc=desc, pen_morte=env.cfg["pen_morte"], teste=r))

    dados = dict(
        culturas=[dict(nome=k["nome"], T_ideal=list(k["T_ideal"]), T_crit=list(k["T_crit"]),
                       M_ideal=list(k["M_ideal"]), M_crit=list(k["M_crit"])) for k in env2.culturas],
        tanque_cap=env2.cfg["tanque_cap"],
        cols=COLS,
        politicas=meta,
        climas=climas,
    )
    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    with open(ARQ_SAIDA, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, separators=(",", ":"))
    print("\ngravado:", ARQ_SAIDA.relative_to(RAIZ), f"({ARQ_SAIDA.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
