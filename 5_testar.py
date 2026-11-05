# -*- coding: utf-8 -*-
"""
5_testar.py
===========
Roda o modelo treinado em imagens NOVAS, desenha as caixas e da um VEREDITO por
imagem: "E ARARA-AZUL" ou "NAO detectei arara-azul". Tambem evita caixas
duplicadas na mesma arara (NMS mais firme).

Uso:
    python 5_testar.py                      # testa as imagens em ./teste/
    python 5_testar.py caminho/foto.jpg     # uma imagem
    python 5_testar.py caminho/da/pasta     # uma pasta inteira

Acha sozinho o best.pt mais recente em runs/detect/.

--- Sobre "dizer que NAO e arara" ---
Este modelo tem UMA classe (arara_azul) e so viu araras no treino, entao ele nao
aprendeu outras especies. A rejeicao de nao-araras aqui e feita pelo LIMIAR DE
CONFIANCA (CONF): se a melhor deteccao ficar abaixo de CONF, consideramos que
NAO ha arara. Funciona bem na maioria dos casos. Para uma rejeicao mais robusta,
e preciso treinar com imagens negativas (veja a conversa).
"""

from __future__ import annotations
import sys
from pathlib import Path

from ultralytics import YOLO

# ------------------------------------------------------------------
CONF = 0.55        # mantido conservador ate calibrar com um conjunto rotulado maior.
IOU = 0.3        # menor = funde caixas sobrepostas (evita marcar a mesma arara 2x)
PADRAO_ENTRADA = Path("teste")
# ------------------------------------------------------------------


def achar_melhor_pt() -> Path | None:
    candidatos = list(Path("runs").rglob("best.pt"))
    return max(candidatos, key=lambda p: p.stat().st_mtime) if candidatos else None


def main():
    pesos = achar_melhor_pt()
    if not pesos:
        print("Nao achei nenhum best.pt em runs/. Treine o modelo antes (4_treinar.py).")
        return
    print(f"Usando modelo: {pesos}")
    modelo = YOLO(str(pesos))

    entrada = Path(sys.argv[1]) if len(sys.argv) > 1 else PADRAO_ENTRADA
    if not entrada.exists():
        print(f"Caminho nao encontrado: {entrada}")
        if entrada == PADRAO_ENTRADA:
            print("Crie a pasta 'teste/' com imagens, ou passe um caminho:")
            print("   python 5_testar.py minha_foto.jpg")
        return

    # conf + iou controlam confianca minima e fusao de caixas sobrepostas
    resultados = modelo.predict(source=str(entrada), conf=CONF, iou=IOU, save=True,
                                name="deteccoes_arara", exist_ok=True)

    print("\n==== RESULTADO POR ARQUIVO ====")
    n_arara, n_nao = 0, 0
    total = len(resultados)
    for indice, r in enumerate(resultados, start=1):
        nome = Path(r.path).name
        confs = sorted((float(b.conf[0]) for b in r.boxes), reverse=True)
        if confs:
            n_arara += 1
            deteccoes = ", ".join(f"{conf:.2f}" for conf in confs)
            print(
                f"[{indice}/{total}] COM ARARA | {nome} | "
                f"{len(confs)} deteccao(oes), confianca(s): {deteccoes}"
            )
        else:
            n_nao += 1
            print(
                f"[{indice}/{total}] SEM ARARA | {nome} | "
                f"nenhuma deteccao acima da confianca {CONF:.2f}"
            )

    print("\n==== RESUMO ====")
    print(f"Com arara: {n_arara} imagem(ns)")
    print(f"Sem arara: {n_nao} imagem(ns)")
    print(f"Total processado: {total} imagem(ns)")
    if resultados:
        print(f"\n>>> Imagens com caixas salvas em:\n    {Path(resultados[0].save_dir).resolve()}")
    print("\nDica: se sobrar caixa dupla na mesma arara, diminua o IOU (ex.: 0.3).")
    print("      Se um nao-passaro for marcado como arara, aumente o CONF (ex.: 0.5).")


if __name__ == "__main__":
    main()