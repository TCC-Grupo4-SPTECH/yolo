from ultralytics import YOLO

# Carrega os seus pesos treinados
model = YOLO("./runs/detect/train-15/weights/best.pt")

# Executa a validação
metrics = model.val(data="./src/yolo/yolo_config.yaml")

# Imprime as métricas de precisão
print(metrics.box.map50)  # mAP na intersecção de 0.50
print(metrics.box.map)    # mAP na média de 0.50 a 0.95
