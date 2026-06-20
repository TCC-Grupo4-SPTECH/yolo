from ultralytics import YOLO


model = YOLO("./runs/detect/train-4/weights/best.pt")

r = model(f"dataset/images/test/arara.jpg")
r[0].save(f"arara.jpg")