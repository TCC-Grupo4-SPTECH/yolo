from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")


# model = YOLO("./src/yolo/yolov8n.pt")

results = model.train(data="./src/yolo/yolo_config.yaml", epochs=10)
print("r1", results)

results = model.val()
print("r2", results)

success = model.export(format="onnx")
print("Model export successful:", success)

