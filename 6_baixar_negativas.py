# -*- coding: utf-8 -*-
"""
6_baixar_negativas.py
=====================
Baixa imagens NEGATIVAS (que NAO sao arara-azul) do iNaturalist para ensinar o
modelo a rejeitar especies parecidas. Foca em passaros coloridos / outras araras,
que e onde o detector confunde (tucano, papagaio, outras araras, periquitos).

As imagens vao para dataset/negativas/ SEM arquivo de label -> no YOLO, imagem
sem .txt = "fundo" (background), ensinando o modelo a nao disparar nelas.

    pip install requests
    python 6_baixar_negativas.py
"""

from __future__ import annotations
import time
from pathlib import Path

import requests

# ------------------------------------------------------------------
# Especies "confundiveis": passaros coloridos e outras araras (NAO a azul).
ESPECIES_NEGATIVAS = [
    "Ramphastos toco",            # tucano-toco
    "Ara ararauna",               # arara-caninde (azul e amarela)
    "Ara chloropterus",           # arara-vermelha
    "Ara macao",                  # araracanga
    "Amazona aestiva",            # papagaio-verdadeiro
    "Eupsittula aurea",           # periquito-rei
    "Ramphastos tucanus",         # tucano-grande
    "Psittacara leucophthalmus",  # periquitao-maracana
]
POR_ESPECIE = 80                  # imagens por especie (~240 no total)
SAIDA = Path("dataset/negativas")
# ------------------------------------------------------------------

API = "https://api.inaturalist.org/v1"
HEADERS = {"User-Agent": "TCC-arara-azul/1.0 (projeto academico; contato: aluno@sptech.school)"}


def resolver_taxon(nome: str):
    r = requests.get(f"{API}/taxa", params={"q": nome, "rank": "species"},
                     headers=HEADERS, timeout=60)
    r.raise_for_status()
    res = r.json().get("results", [])
    return res[0]["id"] if res else None


def baixar_especie(taxon_id: int) -> int:
    baixadas, page = 0, 1
    while baixadas < POR_ESPECIE:
        r = requests.get(f"{API}/observations", headers=HEADERS, timeout=60, params={
            "taxon_id": taxon_id, "photos": "true", "quality_grade": "research",
            "per_page": 50, "page": page, "order_by": "votes",
        })
        r.raise_for_status()
        resultados = r.json().get("results", [])
        if not resultados:
            break
        for obs in resultados:
            if baixadas >= POR_ESPECIE:
                break
            fotos = obs.get("photos") or []
            if not fotos:
                continue
            url = fotos[0].get("url", "").replace("square", "medium")
            destino = SAIDA / f"neg_{taxon_id}_{obs['id']}.jpg"
            if not url or destino.exists():
                continue
            try:
                img = requests.get(url, headers=HEADERS, timeout=60)
                img.raise_for_status()
                destino.write_bytes(img.content)
                baixadas += 1
            except Exception:
                pass
            time.sleep(0.4)
        page += 1
    return baixadas


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    total = 0
    for nome in ESPECIES_NEGATIVAS:
        tid = resolver_taxon(nome)
        if not tid:
            print(f"  {nome}: nao encontrado, pulando.")
            continue
        n = baixar_especie(tid)
        total += n
        print(f"  {nome} (id {tid}): {n} imagens")
    print(f"\nConcluido: {total} imagens negativas em {SAIDA}")
    print("Elas NAO tem arquivo de label (sao 'fundo' para o YOLO).")
    print("Proximo passo: rode o 7_preparar_com_negativas.py para montar o dataset.")


if __name__ == "__main__":
    main()