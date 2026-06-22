# -*- coding: utf-8 -*-
"""
8_experimento_cinza.py
======================
Demonstra, com numero, por que a escala de cinza NAO ajuda no reconhecimento da
arara-azul. Treina um modelo IDENTICO ao seu modelo final (com negativas),
mudando apenas UMA variavel: as imagens sao convertidas para ESCALA DE CINZA.

Etapas (o script faz tudo sozinho):
  1. Copia o dataset final, convertendo cada imagem para tons de cinza
     (3 canais iguais, pois o YOLO espera 3 canais). Labels sao copiados iguais.
  2. Treina o modelo sobre esse dataset cinza, com os mesmos hiperparametros.
  3. Imprime as metricas para comparar com o modelo colorido.

Pre-requisito: dataset/final/ ja montado (com negativas) pelo 7_preparar_com_negativas.py.

    pip install opencv-python
    python 8_experimento_cinza.py
"""

from __future__ import annotations
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO
import torch

# ------------------------------------------------------------------
ORIGEM = Path("dataset/final")          # dataset colorido (com negativas)
CINZA = Path("dataset/final_cinza")     # sera criado
MODELO_BASE = "yolov8m.pt"
EPOCAS = 120
IMGSZ = 640
BATCH = 8
NOME = "arara_yolov8m_cinza"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# ------------------------------------------------------------------


def converter_para_cinza():
    """Copia o dataset convertendo as imagens para cinza (3 canais iguais)."""
    if CINZA.exists():
        shutil.rmtree(CINZA)
    n = 0
    for split in ["train", "val"]:
        (CINZA / "images" / split).mkdir(parents=True, exist_ok=True)
        (CINZA / "labels" / split).mkdir(parents=True, exist_ok=True)
        # imagens -> cinza
        src_img = ORIGEM / "images" / split
        for img in src_img.iterdir():
            if img.suffix.lower() not in IMG_EXT:
                continue
            arr = cv2.imread(str(img))
            if arr is None:
                continue
            cinza = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)          # 1 canal
            cinza3 = cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)        # volta p/ 3 canais iguais
            cv2.imwrite(str(CINZA / "images" / split / img.name), cinza3)
            n += 1
        # labels -> copia identica (incluindo negativas, que nao tem label)
        src_lbl = ORIGEM / "labels" / split
        if src_lbl.exists():
            for lbl in src_lbl.glob("*.txt"):
                shutil.copy(lbl, CINZA / "labels" / split / lbl.name)

    # data.yaml apontando para o dataset cinza
    raiz = CINZA.resolve()
    (CINZA / "data.yaml").write_text(
        f"path: {raiz}\ntrain: images/train\nval: images/val\n\nnc: 1\nnames: [\"arara_azul\"]\n",
        encoding="utf-8")
    print(f"Dataset cinza criado: {n} imagens convertidas em {CINZA}")


def main():
    if not (ORIGEM / "data.yaml").exists():
        print(f"Nao achei {ORIGEM}/data.yaml. Rode o 7_preparar_com_negativas.py antes.")
        return

    print("[1/2] Convertendo o dataset para escala de cinza...")
    converter_para_cinza()

    print("[2/2] Treinando o modelo em escala de cinza...")
    device = 0 if torch.cuda.is_available() else "cpu"
    modelo = YOLO(MODELO_BASE)
    resultados = modelo.train(
        data=str(CINZA / "data.yaml"), epochs=EPOCAS, imgsz=IMGSZ, batch=BATCH,
        device=device, name=NOME, patience=50, lr0=0.003, warmup_epochs=5, cos_lr=True, plots=True,
    )
    metricas = modelo.val()
    print("\n==== METRICAS — MODELO EM ESCALA DE CINZA ====")
    print(f"mAP50:    {metricas.box.map50:.3f}")
    print(f"mAP50-95: {metricas.box.map:.3f}")
    print(f"Precisao: {metricas.box.mp:.3f}")
    print(f"Recall:   {metricas.box.mr:.3f}")
    print("\nComparacao com o modelo COLORIDO (mesmos dados, com negativas):")
    print("  colorido -> mAP50=0.758 | mAP50-95=0.560 | P=0.657 | R=0.725")
    print("  cinza    -> use os valores acima")
    print("\nSe o mAP do cinza ficar menor, esta empiricamente provada a importancia da cor.")
    print("Pasta de resultados:", resultados.save_dir)


if __name__ == "__main__":
    main()