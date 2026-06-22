# -*- coding: utf-8 -*-
"""
7_preparar_com_negativas.py
===========================
Igual ao 3_preparar_dataset.py, mas inclui as imagens NEGATIVAS (sem label) como
"fundo". No YOLO, imagem sem .txt correspondente ensina o modelo a NAO detectar
nada ali -> reduz falsos positivos em passaros parecidos (tucano etc.).

Entradas: dataset/rotuladas/{images,labels}  (positivas)
          dataset/negativas/                 (negativas, sem label)
Saida:    dataset/final/...  +  data.yaml   (sobrescreve o split anterior)

    python 7_preparar_com_negativas.py
"""

from __future__ import annotations
import random
import shutil
from pathlib import Path

POS_IMG = Path("dataset/rotuladas/images")
POS_LBL = Path("dataset/rotuladas/labels")
NEG_IMG = Path("dataset/negativas")
FINAL = Path("dataset/final")
FRACAO_VAL = 0.20
SEMENTE = 42
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _split(itens, fracao):
    n_val = max(1, int(len(itens) * fracao)) if itens else 0
    return itens[n_val:], itens[:n_val]   # (train, val)


def main():
    random.seed(SEMENTE)

    # positivas: so as que tem label
    positivas = [(p, POS_LBL / f"{p.stem}.txt") for p in POS_IMG.iterdir()
                 if p.suffix.lower() in IMG_EXT and (POS_LBL / f"{p.stem}.txt").exists()]
    # negativas: imagens sem label
    negativas = [p for p in NEG_IMG.iterdir() if p.suffix.lower() in IMG_EXT] if NEG_IMG.exists() else []

    if not positivas:
        print("Nenhuma positiva encontrada. Rode o 2_autorotular.py antes.")
        return

    random.shuffle(positivas)
    random.shuffle(negativas)
    pos_tr, pos_val = _split(positivas, FRACAO_VAL)
    neg_tr, neg_val = _split(negativas, FRACAO_VAL)

    # recria estrutura limpa
    for sub in ["images/train", "images/val", "labels/train", "labels/val"]:
        d = FINAL / sub
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # copia positivas (imagem + label)
    for split, conjunto in [("train", pos_tr), ("val", pos_val)]:
        for img, lbl in conjunto:
            shutil.copy(img, FINAL / "images" / split / img.name)
            shutil.copy(lbl, FINAL / "labels" / split / lbl.name)
    # copia negativas (SO imagem, sem label = fundo)
    for split, conjunto in [("train", neg_tr), ("val", neg_val)]:
        for img in conjunto:
            shutil.copy(img, FINAL / "images" / split / img.name)

    raiz = FINAL.resolve()
    yaml = (f"path: {raiz}\n"
            f"train: images/train\n"
            f"val: images/val\n\n"
            f"nc: 1\n"
            f'names: ["arara_azul"]\n')
    (FINAL / "data.yaml").write_text(yaml, encoding="utf-8")

    print("==== DATASET COM NEGATIVAS PREPARADO ====")
    print(f"Treino:    {len(pos_tr)} positivas + {len(neg_tr)} negativas (fundo)")
    print(f"Validacao: {len(pos_val)} positivas + {len(neg_val)} negativas (fundo)")
    print(f"data.yaml: {FINAL / 'data.yaml'}")
    print("\nAgora re-treine: python treino_yolo/4_treinar.py")
    print("(troque o NOME no 4_treinar.py para 'arara_yolov8m_neg' para comparar)")


if __name__ == "__main__":
    main()