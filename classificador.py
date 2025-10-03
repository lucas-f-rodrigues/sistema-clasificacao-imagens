import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.title("📸 Detector de Veículos")

# Carregar modelo treinado YOLOv8
# Ajuste o caminho do best.pt para o que saiu do seu treino
model = YOLO("yolov8n.pt")

uploaded_file = st.file_uploader("Envie uma foto", type=["jpg", "jpeg", "png"])

# Classes do seu dataset
custom_classes = {
    0: "Moto",
    1: "Carro",
    2: "Ônibus",
    3: "Veículo leve",
    4: "Multi-eixo"
}

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Imagem enviada", use_container_width=True)

    # Fazer detecção
    results = model.predict(image)

    st.subheader("🔎 Detecções encontradas:")

    found = False
    for result in results:
        for box, cls, conf in zip(result.boxes.xyxy, result.boxes.cls, result.boxes.conf):
            cls = int(cls)
            if cls in custom_classes:
                found = True
                st.write(
                    f"**{custom_classes[cls]}** detectado com confiança {conf*100:.2f}%"
                )

    if not found:
        st.write("Nenhum veículo detectado.")

    # Mostrar imagem anotada com bounding boxes
    annotated_image = results[0].plot()  # desenha caixas na imagem
    st.image(annotated_image, caption="Resultado da detecção", use_container_width=True)
