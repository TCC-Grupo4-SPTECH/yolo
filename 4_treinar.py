# -*- coding: utf-8 -*-
"""
4_treinar.py  (treino estabilizado — experimento 2)
=============================================
Treina um detector YOLOv8 para a classe arara_azul. Ajustes em relacao a
versao anterior, para evitar a instabilidade que fazia o treino parar cedo:
  - lr0 menor (0.003) e warmup maior  -> comeco mais suave
  - cos_lr=True                       -> decaimento suave da taxa
  - patience=20                       -> interrompe se a validacao estagnar
  - modelo yolov8m (sua GPU aguenta)  -> um pouco mais forte

Saidas em runs/detect/<NOME>/: best.pt, results.csv, confusion_matrix.png, etc.

    python 4_treinar.py
"""

from __future__ import annotations
from pathlib import Path

from ultralytics import YOLO
import torch

# ------------------------------------------------------------------
MODELO_BASE = "yolov8m.pt"   # 'm' = medium. Se a GPU faltar memoria, volte p/ 'yolov8s.pt'.
DATA = "dataset/final/data.yaml"
EPOCAS = 100
IMGSZ = 640
BATCH = 8                    # RTX 3050 tem 4GB; batch 8 e seguro p/ yolov8m. Se faltar, use 4.
NOME = "arara_yolov8m_neg_exp2"
# ------------------------------------------------------------------


def main():
    if not Path(DATA).exists():
        print(f"Nao achei {DATA}. Rode o 3_preparar_dataset.py antes.")
        return

    if torch.cuda.is_available():
        print(f"Treinando na GPU: {torch.cuda.get_device_name(0)}")
        device = 0
    else:
        print("Sem GPU detectada -> CPU (mais lento).")
        device = "cpu"

    modelo = YOLO(MODELO_BASE)
    resultados = modelo.train(
        data=DATA,
        epochs=EPOCAS,
        imgsz=IMGSZ,
        batch=BATCH,
        device=device,
        name=NOME,
        patience=20,          # evita prolongar o treino sem melhora na validacao
        lr0=0.003,            # taxa inicial menor (estabiliza)
        warmup_epochs=5,      # aquecimento mais longo
        cos_lr=True,          # decaimento suave da taxa de aprendizado
        plots=True,
    )
    print("\nTreino concluido. Pasta de resultados:", resultados.save_dir)

    metricas = modelo.val()
    print("\n==== METRICAS FINAIS (validacao) ====")
    print(f"mAP50:    {metricas.box.map50:.3f}")
    print(f"mAP50-95: {metricas.box.map:.3f}")
    print(f"Precisao: {metricas.box.mp:.3f}")
    print(f"Recall:   {metricas.box.mr:.3f}")
    print(f"\nPesos treinados em: {resultados.save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()  