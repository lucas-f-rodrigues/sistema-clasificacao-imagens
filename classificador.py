import streamlit as st
from PIL import Image
from ultralytics import YOLO
import cv2
import numpy as np

st.title("📸 Detector de Pessoas e Veículos")

# Carrega o modelo YOLOv8 pré-treinado no COCO
model = YOLO("yolov8n.pt")

# Tradução das classes principais para português
coco_pt = {
    "person": "Pessoa",
    "car": "Carro",
    "motorcycle": "Moto",
    "bus": "Ônibus",
    "truck": "Caminhão",
    "bicycle": "Bicicleta"
}

uploaded_file = st.file_uploader("Envie uma foto", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Imagem enviada", use_container_width=True)

    # Fazer detecção
    results = model.predict(image, conf=0.25)  # conf=0.25 é o mínimo para processar

    st.subheader("🔎 Detecções encontradas (≥ 50% de confiança):")

    found = False
    filtered_boxes = []

    for result in results:
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            if conf >= 0.5:  # filtro de confiança
                class_name = model.names[int(cls)]
                class_name_pt = coco_pt.get(class_name, class_name)
                found = True
                st.write(f"**{class_name_pt}** detectado com confiança {conf*100:.2f}%")
                filtered_boxes.append((box, class_name_pt, conf))

    if not found:
        st.write("Nenhum veículo ou pessoa detectado com confiança ≥ 50%.")
    else:
        # Desenhar apenas as detecções filtradas na imagem
        img_np = np.array(image.convert("RGB"))
        for box, name, conf in filtered_boxes:
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(img_np, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{name} {conf*100:.1f}%"
            cv2.putText(img_np, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        st.image(img_np, caption="Resultado da detecção", use_container_width=True)
