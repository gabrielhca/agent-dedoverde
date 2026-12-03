"""Monta a página animada da estufa a partir do modelo e do episódio gerado.

Lê web/estufa_modelo.html, troca o marcador __DADOS__ pelo conteúdo de
resultados/episodios/episodios.json e grava docs/estufa/index.html.
Só entram na página as políticas de POLITICAS (as da apresentação).
O resultado é um arquivo único, que abre direto no navegador.

Uso (na raiz do repositório, depois de scripts/gerar_episodios.py):
    python scripts/montar_pagina.py
"""

import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ARQ_MODELO = RAIZ / "web" / "estufa_modelo.html"
ARQ_DADOS = RAIZ / "resultados" / "episodios" / "episodios.json"
ARQ_SAIDA = RAIZ / "docs" / "estufa" / "index.html"
MARCADOR = "__DADOS__"

# políticas mostradas na página, na ordem dos botões
POLITICAS = ["termostato", "limite", "dqn1", "ppo1"]

# descrições sem falar de versão (a apresentação mostra uma só)
DESCRICOES = {
    "dqn1": "DQN treinado por 1 milhão de passos (γ = 0,99, morte −100). "
    "Escolhe sempre a ação de maior Q.",
    "ppo1": "PPO com 36 ações (γ = 0,99, morte −100). "
    "Escolhe sempre a ação mais provável do ator.",
}


def filtrar(dados):
    """Mantém só as políticas de POLITICAS e troca as descrições de DESCRICOES."""
    por_id = {p["id"]: p for p in dados["politicas"]}
    dados["politicas"] = [por_id[i] for i in POLITICAS]
    for clima in dados["climas"]:
        eps = {e["id"]: e for e in clima["eps"]}
        clima["eps"] = [eps[i] for i in POLITICAS]
    for p in dados["politicas"]:
        p["desc"] = DESCRICOES.get(p["id"], p["desc"])
    return dados


def main():
    modelo = ARQ_MODELO.read_text(encoding="utf-8")
    dados = filtrar(json.loads(ARQ_DADOS.read_text(encoding="utf-8")))
    dados = json.dumps(dados, ensure_ascii=False, separators=(",", ":"))
    if modelo.count(MARCADOR) != 1:
        raise SystemExit(
            f"esperava o marcador {MARCADOR} uma única vez em {ARQ_MODELO.name}"
        )
    ARQ_SAIDA.parent.mkdir(parents=True, exist_ok=True)
    ARQ_SAIDA.write_text(modelo.replace(MARCADOR, dados), encoding="utf-8")
    print(
        f"gravado: {ARQ_SAIDA.relative_to(RAIZ)} ({ARQ_SAIDA.stat().st_size / 1024:.0f} KB)"
    )


if __name__ == "__main__":
    main()
