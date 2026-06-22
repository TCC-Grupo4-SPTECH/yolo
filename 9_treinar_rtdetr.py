# -*- coding: utf-8 -*-
"""
9_treinar_rtdetr.py
===================
Treina um RT-DETR-L (detector transformer) nas MESMAS condicoes do seu YOLOv8m
final, para uma comparacao justa de arquiteturas. Usa o MESMO dataset
(dataset/final/data.yaml, com as negativas) — nao precisa mexer em nada.

Observacoes para a RTX 3050 (4 GB):
  - RT-DETR-L e mais pesado que o YOLOv8m. Se faltar memoria (erro "CUDA out of
    memory"), reduza BATCH de 4 para 2.
  - O treino tende a ser mais lento que o do YOLO.

    python 9_treinar_rtdetr.py
Saidas em runs/detect/<NOME>/: best.pt, confusion_matrix.png, results.csv, etc.
"""

from __future__ import annotations
from pathlib import Path

from ultralytics import RTDETR
import torch

# ------------------------------------------------------------------
MODELO_BASE = "rtdetr-l.pt"   # baixa sozinho na 1a vez
DATA = "dataset/final/data.yaml"   # MESMO dataset do YOLO (com negativas)
EPOCAS = 40                   # mesmo numero do YOLO final, p/ comparacao justa
IMGSZ = 640
BATCH = 2
                   # RT-DETR e pesado; comece com 4 (se faltar memoria, use 2)
NOME = "arara_rtdetr_l"
# ------------------------------------------------------------------


def main():
    if not Path(DATA).exists():
        print(f"Nao achei {DATA}. Rode o 7_preparar_com_negativas.py antes.")
        return

    if torch.cuda.is_available():
        print(f"Treinando na GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("Sem GPU detectada -> CPU (muito lento para RT-DETR).")
        device = "cpu"

    print(f"Modelo: {MODELO_BASE} | epocas: {EPOCAS} | batch: {BATCH} | imgsz: {IMGSZ}")
    print("Dica: se aparecer 'CUDA out of memory', reduza BATCH para 2 no topo do arquivo.\n")

    modelo = RTDETR(MODELO_BASE)
    resultados = modelo.train(
        data=DATA,
        epochs=EPOCAS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=device,
        name=NOME,
        patience=50,
        plots=True,           # gera a matriz de confusao automaticamente
    )
    print("\nTreino concluido. Pasta de resultados:", resultados.save_dir)

    metricas = modelo.val()
    print("\n==== METRICAS FINAIS — RT-DETR-L (validacao) ====")
    print(f"mAP50:    {metricas.box.map50:.3f}")
    print(f"mAP50-95: {metricas.box.map:.3f}")
    print(f"Precisao: {metricas.box.mp:.3f}")
    print(f"Recall:   {metricas.box.mr:.3f}")
    print(f"\nPesos em: {resultados.save_dir}/weights/best.pt")
    print("\nCompare com o YOLOv8m final:")
    print("  YOLOv8m -> mAP50=0.850 | mAP50-95=0.703 | P=0.841 | R=0.776")
    print("  RT-DETR -> use os valores acima")


if __name__ == "__main__":
    main()