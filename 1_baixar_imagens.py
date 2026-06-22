# -*- coding: utf-8 -*-
"""
1_baixar_imagens.py
===================
Baixa fotos de arara-azul (Anodorhynchus hyacinthinus) do iNaturalist para montar
o dataset de treino. Sem cadastro/chave. Resolve o ID da especie pelo nome.

Saidas:
  dataset/images_raw/        -> as imagens .jpg
  dataset/creditos_imagens.csv -> origem/licenca de cada foto (para citar no artigo)

    pip install requests
    python 1_baixar_imagens.py
(Requer internet.)
"""

from __future__ import annotations
import csv
import time
from pathlib import Path

import requests

# ------------------------------------------------------------------
ESPECIE = "Anodorhynchus hyacinthinus"
N_IMAGENS = 2000         # quantas fotos baixar (comece com 200-300)
TAMANHO = "medium"       # square | small | medium | large
SAIDA = Path("dataset/images_raw")
CREDITOS = Path("dataset/creditos_imagens.csv")
# ------------------------------------------------------------------

API = "https://api.inaturalist.org/v1"
# o iNaturalist pede um User-Agent identificavel
HEADERS = {"User-Agent": "TCC-arara-azul/1.0 (projeto academico; contato: aluno@sptech.school)"}


def resolver_taxon(nome: str) -> int:
    r = requests.get(f"{API}/taxa", params={"q": nome, "rank": "species"},
                     headers=HEADERS, timeout=60)
    r.raise_for_status()
    res = r.json().get("results", [])
    if not res:
        raise RuntimeError(f"Nao encontrei o taxon '{nome}' no iNaturalist.")
    taxon = res[0]
    print(f"Especie: {taxon.get('name')} (taxon_id={taxon.get('id')}, "
          f"{taxon.get('observations_count','?')} observacoes no iNat)")
    return taxon["id"]


def baixar():
    SAIDA.mkdir(parents=True, exist_ok=True)
    taxon_id = resolver_taxon(ESPECIE)

    creditos = []
    baixadas, page = 0, 1
    print(f"Baixando ate {N_IMAGENS} imagens...")
    while baixadas < N_IMAGENS:
        r = requests.get(f"{API}/observations", headers=HEADERS, timeout=60, params={
            "taxon_id": taxon_id,
            "photos": "true",
            "quality_grade": "research",   # observacoes validadas pela comunidade
            "per_page": 200,
            "page": page,
            "order_by": "votes",           # comeca pelas fotos "melhores"
        })
        r.raise_for_status()
        resultados = r.json().get("results", [])
        if not resultados:
            print("Acabaram as observacoes disponiveis.")
            break

        for obs in resultados:
            if baixadas >= N_IMAGENS:
                break
            fotos = obs.get("photos") or []
            if not fotos:
                continue
            foto = fotos[0]
            url = foto.get("url", "").replace("square", TAMANHO)
            if not url:
                continue
            destino = SAIDA / f"inat_{obs['id']}.jpg"
            if destino.exists():
                continue
            try:
                img = requests.get(url, headers=HEADERS, timeout=60)
                img.raise_for_status()
                destino.write_bytes(img.content)
                baixadas += 1
                creditos.append({
                    "arquivo": destino.name,
                    "observacao_id": obs["id"],
                    "url_foto": url,
                    "licenca": foto.get("license_code") or "sem_licenca_explicita",
                    "atribuicao": foto.get("attribution", ""),
                })
                if baixadas % 25 == 0:
                    print(f"  {baixadas}/{N_IMAGENS} imagens...")
            except Exception as e:
                print(f"  falhou {url[:60]}: {e}")
            time.sleep(0.4)   # cortesia (limite ~60/min)
        page += 1

    # salva creditos
    if creditos:
        with open(CREDITOS, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(creditos[0].keys()))
            w.writeheader(); w.writerows(creditos)

    print(f"\nConcluido: {baixadas} imagens em {SAIDA}")
    print(f"Creditos salvos em {CREDITOS}")
    # resumo de licencas (util para o artigo)
    if creditos:
        from collections import Counter
        lic = Counter(c["licenca"] for c in creditos)
        print("Licencas das fotos:", dict(lic))


if __name__ == "__main__":
    baixar()