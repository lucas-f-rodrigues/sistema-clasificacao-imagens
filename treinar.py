from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # ou yolov8s.pt para mais precisão

model.train(
    data="vehicle_data.yaml",
    epochs=5,
    imgsz=640,
    batch=16,
    augment=True,
    project="vehicle_yolo",
    name="vehicle_expanded_model",
    pretrained=True
)
