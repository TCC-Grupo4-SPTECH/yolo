# -*- coding: utf-8 -*-
"""
10_webcam_passaros.py
=====================
Simula a camera de BORDA (IoT edge): le a webcam do notebook continuamente e roda
o YOLO26n generico (pre-treinado no COCO) a cada N frames, procurando somente a
classe "bird" (passaro). Os frames intermediarios sao lidos (para nao acumular
imagens atrasadas no buffer da camera) mas nao passam pelo modelo.

Na janela aparecem as caixas da ultima deteccao, o FPS da camera, o tempo de
inferencia e um aviso quando ha passaro na cena.

    python 10_webcam_passaros.py

Teclas:  q ou ESC -> sair
"""

from __future__ import annotations
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

# ------------------------------------------------------------------
MODELO = Path("weights/yolo26n.pt")   # se nao existir, o Ultralytics baixa "yolo26n.pt"
CAMERA = 0              # 0 = webcam do notebook. Tambem aceita "video.mp4" ou "rtsp://..."
ANALISAR_A_CADA = 5     # roda o YOLO 1 vez a cada 5 frames lidos
CONF = 0.25             # baixo de proposito: na borda e melhor sobrar do que perder ave
IMGSZ = 640
CLASSE_BIRD_COCO = 14   # indice de "bird" no COCO
JANELA = "Camera de borda - deteccao de passaros (q para sair)"
# ------------------------------------------------------------------


def abrir_camera(fonte):
    # no Windows, CAP_DSHOW abre a webcam bem mais rapido que o backend padrao
    if isinstance(fonte, int):
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(fonte)


def desenhar(frame, caixas, passaro_na_cena, fps_cam, ms_inferencia):
    for (x1, y1, x2, y2, conf) in caixas:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(frame, f"bird {conf:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    status = "PASSARO DETECTADO" if passaro_na_cena else "sem passaro"
    cor = (0, 200, 0) if passaro_na_cena else (180, 180, 180)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)
    cv2.putText(frame, f"camera: {fps_cam:.0f} fps | YOLO a cada {ANALISAR_A_CADA} frames"
                       f" | inferencia: {ms_inferencia:.0f} ms",
                (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    pesos = str(MODELO) if MODELO.exists() else "yolo26n.pt"
    modelo = YOLO(pesos)
    print(f"Modelo: {pesos} | dispositivo: {'GPU' if device == 0 else 'CPU'}")

    cap = abrir_camera(CAMERA)
    if not cap.isOpened():
        print(f"Nao consegui abrir a camera {CAMERA!r}. Ela esta em uso por outro programa?")
        return

    n_frame, n_inferencias, n_com_passaro = 0, 0, 0
    caixas, passaro_na_cena, ms_inferencia = [], False, 0.0
    t_ultimo, fps_cam = time.perf_counter(), 0.0
    estava_com_passaro = False

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Fim do video ou falha ao ler a camera.")
                break
            n_frame += 1

            # FPS da camera (media movel simples)
            agora = time.perf_counter()
            fps_cam = 0.9 * fps_cam + 0.1 * (1.0 / max(agora - t_ultimo, 1e-6))
            t_ultimo = agora

            # so roda o YOLO a cada N frames; nos outros reaproveita as ultimas caixas
            if n_frame % ANALISAR_A_CADA == 0:
                t0 = time.perf_counter()
                r = modelo.predict(frame, classes=[CLASSE_BIRD_COCO], conf=CONF,
                                   imgsz=IMGSZ, device=device, verbose=False)[0]
                ms_inferencia = (time.perf_counter() - t0) * 1000
                n_inferencias += 1

                caixas = [(*map(int, b.xyxy[0].tolist()), float(b.conf[0])) for b in r.boxes]
                passaro_na_cena = len(caixas) > 0
                if passaro_na_cena:
                    n_com_passaro += 1

                # avisa no terminal so quando o estado muda (evita spam)
                if passaro_na_cena and not estava_com_passaro:
                    confs = ", ".join(f"{c[4]:.2f}" for c in caixas)
                    print(f"[{time.strftime('%H:%M:%S')}] passaro apareceu "
                          f"({len(caixas)} caixa(s), conf: {confs})")
                elif not passaro_na_cena and estava_com_passaro:
                    print(f"[{time.strftime('%H:%M:%S')}] passaro saiu da cena")
                estava_com_passaro = passaro_na_cena

            desenhar(frame, caixas, passaro_na_cena, fps_cam, ms_inferencia)
            cv2.imshow(JANELA, frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), 27):   # q ou ESC
                break
            if cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:  # fechou no X
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\n==== RESUMO DA SESSAO ====")
    print(f"Frames lidos:               {n_frame}")
    print(f"Frames analisados pelo YOLO: {n_inferencias} "
          f"({100 * n_inferencias / max(n_frame, 1):.0f}% dos frames)")
    print(f"Analises com passaro:        {n_com_passaro}")


if __name__ == "__main__":
    main()
