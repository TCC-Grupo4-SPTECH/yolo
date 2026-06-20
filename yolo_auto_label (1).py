from ultralytics import YOLO
import shutil
import random
from pathlib import Path

folder = Path("./backup/val/arara_azul")

model = YOLO("./runs/detect/train-4/weights/best.pt")

arquivos_imagem = [arquivo for arquivo in folder.iterdir() if arquivo.is_file()]

for arquivo in arquivos_imagem:
    name, ext = arquivo.name.split(".")
    results = model(f"backup/val/arara_azul/{name}.jpg")
    # save testfile
    results[0].save()

    # save labels
    # with open(f"./output/{name}.txt", "w") as f:
    #     for box in results[0].boxes:

    #         cls = int(box.cls[0])

    #         x1, y1, x2, y2 = box.xyxy[0]

    #         img_w = results[0].orig_shape[1]
    #         img_h = results[0].orig_shape[0]

    #         x_center = ((x1 + x2) / 2) / img_w
    #         y_center = ((y1 + y2) / 2) / img_h

    #         width = (x2 - x1) / img_w
    #         height = (y2 - y1) / img_h

    #         f.write(
    #             f"{cls} {x_center} {y_center} {width} {height}\n"
    #         )
