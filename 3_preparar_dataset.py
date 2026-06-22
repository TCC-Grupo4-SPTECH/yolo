# -*- coding: utf-8 -*-
"""
3_preparar_dataset.py
=====================
Organiza as imagens auto-rotuladas em treino/validacao (split 80/20) na estrutura
que o YOLO espera, e gera o data.yaml com CAMINHOS ABSOLUTOS (evita o problema de
caminho relativo que quebrou o config antigo).

Entrada:  dataset/rotuladas/{images,labels}
Saidas:   dataset/final/images/{train,val}
          dataset/final/labels/{train,val}
          dataset/final/data.yaml

    python 3_preparar_dataset.py
"""

from __future__ import annotations
import random
import shutil
from pathlib import Path

# ------------------------------------------------------------------
ENTRADA_IMG = Path("dataset/rotuladas/images")
ENTRADA_LBL = Path("dataset/rotuladas/labels")
FINAL = Path("dataset/final")
FRACAO_VAL = 0.20        # 20% para validacao
SEMENTE = 42             # reprodutibilidade
# ------------------------------------------------------------------


def main():
    random.seed(SEMENTE)
    imagens = sorted(p for p in ENTRADA_IMG.iterdir()
                     if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
    # so mantem imagens que tem label correspondente
    pares = [(img, ENTRADA_LBL / f"{img.stem}.txt") for img in imagens]
    pares = [(i, l) for i, l in pares if l.exists()]
    if not pares:
        print("Nenhum par imagem+label encontrado. Rode o 2_autorotular.py antes.")
        return

    random.shuffle(pares)
    n_val = max(1, int(len(pares) * FRACAO_VAL))
    val, train = pares[:n_val], pares[n_val:]

    # cria estrutura limpa
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        d = FINAL / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    for split, conjunto in [("train", train), ("val", val)]:
        for img, lbl in conjunto:
            shutil.copy(img, FINAL / "images" / split / img.name)
            shutil.copy(lbl, FINAL / "labels" / split / lbl.name)

    # data.yaml com caminhos ABSOLUTOS (a prova de erro de pasta)
    raiz = FINAL.resolve()
    yaml = (
        f"path: {raiz}\n"
        f"train: images/train\n"
        f"val: images/val\n\n"
        f"nc: 1\n"
        f'names: ["arara_azul"]\n'
    )
    (FINAL / "data.yaml").write_text(yaml, encoding="utf-8")

    print("==== DATASET PREPARADO ====")
    print(f"Treino:     {len(train)} imagens")
    print(f"Validacao:  {len(val)} imagens")
    print(f"data.yaml:  {FINAL / 'data.yaml'}")
    print("\nConteudo do data.yaml:")
    print(yaml)


if __name__ == "__main__":
    main()