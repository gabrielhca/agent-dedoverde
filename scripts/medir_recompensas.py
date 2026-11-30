"""Estudo que levou à versão 2: como cada recompensa candidata ordena as políticas fixas.

Roda as políticas fixas (aleatória, termostato, no limite, racionamento e o
racionamento antigo, que usava os dias que faltam) nos 100 climas de teste
(sementes 0–99), registra hora a hora as parcelas da recompensa (conforto de
cada cultura, mortes, custos) e recalcula com elas cada recompensa candidata,
para vários γ. A régua é a colheita (viva no dia 30 × conforto médio), que não
depende de nenhuma recompensa.

    python scripts/medir_recompensas.py            # tabela de concordância (teste)
    python scripts/medir_recompensas.py ajuste     # ajuste da reserva do racionamento (1000–1099)

Não altera o ambiente: uma subclasse só lê as parcelas depois de cada passo.
Leva alguns minutos em CPU.
"""
import itertools
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from estufa import (EstufaEnv, distancia, politica_aleatoria, politica_termostato,  # noqa: E402
                    politica_limite, _temperatura_termostato, MARGEM_LIMITE)

H, N = 720, 2
SAFRA = 0.5 * H        # o máximo que uma cultura ganha em 30 dias (360)
GAMMAS = [0.99, 0.995, 0.999, 1.0]


class EnvMedido(EstufaEnv):
    """Versão 1 do ambiente que guarda, a cada passo, as parcelas da recompensa."""

    def step(self, acao):
        viva_antes = self.viva.copy()
        obs, r, term, trunc, info = super().step(acao)
        conf = np.zeros(self.n)
        for i, k in enumerate(self.culturas):
            if viva_antes[i] and self.viva[i]:
                d = max(distancia(self.T_in, k["T_ideal"], k["T_crit"]),
                        distancia(self.M[i], k["M_ideal"], k["M_crit"]))
                conf[i] = 1.0 if d == 0 else self.cfg["r_fora"] * (1 - d)
        morte = viva_antes & ~self.viva
        custo = conf.sum() / self.n - self.cfg["pen_morte"] * morte.sum() - r
        info.update(conf_passo=conf, morte=morte, custo=custo)
        return obs, r, term, trunc, info


def faz_racionamento(reserva, prev_lim):
    """O racionamento do estufa.py com a reserva e o limiar de previsão como parâmetros."""
    def pol(env, obs, info):
        a, v = _temperatura_termostato(info["T_in"])
        folga = info["tanque"] > reserva or info["prev"] > prev_lim
        irr = [int(info["M"][i] < (k["M_ideal"][0] + 5 if folga else k["M_crit"][0] + MARGEM_LIMITE))
               for i, k in enumerate(env.culturas)]
        return env.codificar(irr, a, v)
    return pol


def faz_racionamento_calendario(litros_dia):
    """O racionamento antigo: conforto se o tanque dá para o resto do mês a
    `litros_dia`. Usa os dias que faltam, que a versão 1 não observa."""
    def pol(env, obs, info):
        a, v = _temperatura_termostato(info["T_in"])
        folga = info["tanque"] >= litros_dia * (env.max_passos - info["t"]) / 24
        irr = [int(info["M"][i] < (k["M_ideal"][0] + 5 if folga else k["M_crit"][0] + MARGEM_LIMITE))
               for i, k in enumerate(env.culturas)]
        return env.codificar(irr, a, v)
    return pol


def episodio(env, pol, seed):
    obs, info = env.reset(seed=seed)
    conf, morte, custo = np.zeros((H, N)), np.zeros((H, N), bool), np.zeros(H)
    t = 0
    while True:
        obs, r, term, trunc, info = env.step(pol(env, obs, info))
        conf[t], morte[t], custo[t] = info["conf_passo"], info["morte"], info["custo"]
        t += 1
        if term or trunc:
            break
    return dict(conf=conf, morte=morte, custo=custo, viva=info["viva"].copy(),
                agua=info["agua_gasta"], L=t)


def colheita(ep):
    return float((ep["viva"] * ep["conf"].mean(0)).mean())


def recompensas(ep, opcao):
    """Recompensa por hora de cada opção, a partir das parcelas registradas."""
    conf, morte, custo, viva = ep["conf"], ep["morte"], ep["custo"], ep["viva"]
    hora = conf.sum(1) / N
    if opcao == "v1":
        r = hora - 100 * morte.sum(1) - custo
    elif opcao == "A: morte = −360":
        r = hora - SAFRA * morte.sum(1) - custo
    elif opcao == "B: bônus fixo de 360":
        r = hora - custo
        r[-1] += SAFRA * viva.sum()
    elif opcao == "B: só colheita proporcional":
        r = -custo.copy()
        r[-1] += (H / N) * (conf.mean(0) * viva).sum()
    elif opcao == "B: proporcional + conforto/hora":
        r = hora - custo
        r[-1] += (H / N) * (conf.mean(0) * viva).sum()
    r[ep["L"]:] = 0.0
    return r


OPCOES = ["v1", "A: morte = −360", "B: bônus fixo de 360",
          "B: só colheita proporcional", "B: proporcional + conforto/hora"]


def retorno(r, g):
    return float((r * g ** np.arange(len(r))).sum())


def tabela_politicas(res):
    print(f"{'política':24s} {'colheita':>8s} {'2 vivas':>7s} {'nenhuma':>7s} {'%ideal':>7s} {'água':>6s}")
    for nome, eps in res.items():
        v = np.array([e["viva"].sum() for e in eps])
        print(f"{nome:24s} {np.mean([colheita(e) for e in eps]):8.3f} {np.sum(v == 2):7d} "
              f"{np.sum(v == 0):7d} {100 * np.mean([(e['conf'] == 1).mean() for e in eps]):6.1f}% "
              f"{np.mean([e['agua'] for e in eps]):6.0f}")


def concordancia(res, opcao, g):
    """Fração dos pares de políticas, clima a clima, em que retorno e colheita
    apontam a mesma vencedora; e a ordem das médias do retorno."""
    nomes = list(res)
    acertos = total = 0
    medias = {n: 0.0 for n in nomes}
    for s in range(len(res[nomes[0]])):
        R = {n: retorno(recompensas(res[n][s], opcao), g) for n in nomes}
        Q = {n: colheita(res[n][s]) for n in nomes}
        for n in nomes:
            medias[n] += R[n] / len(res[nomes[0]])
        for a, b in itertools.combinations(nomes, 2):
            if abs(Q[a] - Q[b]) >= 1e-3:
                total += 1
                acertos += (R[a] - R[b]) * (Q[a] - Q[b]) > 0
    return acertos / total, sorted(nomes, key=lambda n: -medias[n]), medias


def main():
    env = EnvMedido()
    if len(sys.argv) > 1 and sys.argv[1] == "ajuste":
        pols = {f"reserva {R} L, prev > {p}": faz_racionamento(R, p)
                for R in [300, 500, 700, 900, 1100] for p in [0.5, 0.7, 1.01]}
        res = {n: [episodio(env, p, s) for s in range(1000, 1100)] for n, p in pols.items()}
        print("Ajuste do racionamento (sementes 1000–1099, fora do teste); prev > 1.01 = ignora a previsão")
        tabela_politicas(res)
        return
    pols = {"aleatória": politica_aleatoria, "termostato": politica_termostato,
            "no limite": politica_limite, "racionamento": faz_racionamento(700, 0.5),
            "racion. calendário 40": faz_racionamento_calendario(40)}
    res = {n: [episodio(env, p, s) for s in range(100)] for n, p in pols.items()}
    print("Políticas fixas nos 100 climas de teste (sementes 0–99)")
    tabela_politicas(res)
    for op in OPCOES:
        print(f"\n-- {op}")
        for g in GAMMAS:
            c, ordem, medias = concordancia(res, op, g)
            print(f"   γ = {g:<5}: concorda em {100 * c:5.1f}% dos pares | "
                  + " > ".join(f"{n} ({medias[n]:.0f})" for n in ordem))


if __name__ == "__main__":
    main()
