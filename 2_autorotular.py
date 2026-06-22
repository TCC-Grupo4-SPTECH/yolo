# -*- coding: utf-8 -*-
"""
2_autorotular.py
================
Auto-rotula as imagens de arara-azul usando um YOLO pre-treinado no COCO, que ja
sabe detectar "bird" (passaro). Como toda imagem e de arara-azul, cada caixa de
passaro vira uma caixa da classe 0 = arara_azul, no formato YOLO.

Tambem FILTRA o dataset: imagens onde nenhum passaro e detectado sao ignoradas
(provavelmente penas, ninhos, paisagens) — isso vira metrica de data quality.

Entrada: dataset/images_raw/
Saidas:
  dataset/rotuladas/images/   -> imagens aproveitadas
  dataset/rotuladas/labels/   -> .txt no formato YOLO (uma linha por caixa)
  dataset/descartadas/        -> imagens sem passaro detectado (para voce conferir)

    pip install ultralytics
    python 2_autorotular.py
(Baixa sozinho o modelo yolov8n.pt na primeira vez.)
"""

from __future__ import annotations
import shutil
from pathlib import Path

from ultralytics import YOLO

# ------------------------------------------------------------------
ENTRADA = Path("dataset/images_raw")
IMG_OUT = Path("dataset/rotuladas/images")
LBL_OUT = Path("dataset/rotuladas/labels")
DESCARTE = Path("dataset/descartadas")

CONF_MIN = 0.25          # confianca normal para aceitar uma deteccao
CONF_RESGATE = 0.05      # se a imagem ficaria vazia, aceita a melhor caixa acima disto
CLASSE_BIRD_COCO = 14    # indice de "bird" no dataset COCO
# Modelo COCO usado SO para rotular. Maior = detecta mais araras dificeis.
#   yolov8n (rapido, fraco) < yolov8m < yolov8l < yolov8x (lento, melhor)
# Se ainda sobrar arara boa nas descartadas, troque para "yolov8x.pt".
MODELO_ROTULAGEM = "yolov8l.pt"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
# ------------------------------------------------------------------


def caixas_yolo(res):
    """Devolve as linhas YOLO das deteccoes de passaro. Estrategia em 2 niveis:
    1) todas as caixas com conf >= CONF_MIN;
    2) se nenhuma, resgata a MELHOR caixa de passaro com conf >= CONF_RESGATE
       (toda imagem e arara-azul, entao um passaro fraco ainda e a arara)."""
    h, w = res.orig_shape

    def linha(box):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        xc = ((x1 + x2) / 2) / w; yc = ((y1 + y2) / 2) / h
        bw = (x2 - x1) / w; bh = (y2 - y1) / h
        return f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"

    passaros = [b for b in res.boxes if int(b.cls[0]) == CLASSE_BIRD_COCO]
    fortes = [b for b in passaros if float(b.conf[0]) >= CONF_MIN]
    if fortes:
        return [linha(b) for b in fortes], False
    fracos = [b for b in passaros if float(b.conf[0]) >= CONF_RESGATE]
    if fracos:
        melhor = max(fracos, key=lambda b: float(b.conf[0]))
        return [linha(melhor)], True   # True = veio do resgate
    return [], False


def main():
    for d in (IMG_OUT, LBL_OUT, DESCARTE):
        d.mkdir(parents=True, exist_ok=True)

    modelo = YOLO(MODELO_ROTULAGEM)   # detector generico pre-treinado no COCO
    print(f"Modelo de rotulagem: {MODELO_ROTULAGEM} (baixa sozinho na 1a vez)")
    imagens = [p for p in ENTRADA.iterdir() if p.suffix.lower() in IMG_EXT]
    print(f"{len(imagens)} imagens para processar...")

    com_passaro, sem_passaro, total_caixas, resgatadas = 0, 0, 0, 0
    for i, img in enumerate(imagens, 1):
        res = modelo(str(img), verbose=False)[0]
        linhas, foi_resgate = caixas_yolo(res)

        if linhas:
            shutil.copy(img, IMG_OUT / img.name)
            (LBL_OUT / f"{img.stem}.txt").write_text("\n".join(linhas))
            com_passaro += 1
            total_caixas += len(linhas)
            resgatadas += 1 if foi_resgate else 0
        else:
            shutil.copy(img, DESCARTE / img.name)
            sem_passaro += 1

        if i % 25 == 0:
            print(f"  {i}/{len(imagens)} processadas...")

    print("\n==== RESULTADO DA AUTO-ROTULAGEM ====")
    print(f"Imagens com passaro detectado (aproveitadas): {com_passaro}")
    print(f"  destas, recuperadas pelo resgate (conf baixa): {resgatadas}")
    print(f"Imagens sem passaro (descartadas):            {sem_passaro}")
    if imagens:
        print(f"Taxa de aproveitamento: {100*com_passaro/len(imagens):.1f}%")
    print(f"Total de caixas (araras) marcadas:            {total_caixas}")
    print(f"\nImagens rotuladas em: {IMG_OUT}")
    print(f"Labels em:            {LBL_OUT}")
    print(f"Descartadas (confira) em: {DESCARTE}")


if __name__ == "__main__":
    main()