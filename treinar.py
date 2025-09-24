from ultralytics import YOLO

# Dataset já organizado em dataset/train, dataset/val, dataset/test
dataset_path = "dataset"

# Carrega um modelo pré-treinado de classificação (baseado no ImageNet)
model = YOLO("yolov8n-cls.pt")

# Treinamento
model.train(
    data=dataset_path,
    epochs=5,
    imgsz=224,
    project="runs/classify",
    name="mamao_berinjela"
)

# Depois de treinar, o modelo final estará em:
# runs/classify/mamao_berinjela/weights/best.pt
