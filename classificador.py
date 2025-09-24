import streamlit as st
from ultralytics import YOLO
from PIL import Image
import torch

st.set_page_config(page_title="Classificação Mamão vs Jiló", page_icon="")

@st.cache_resource
def load_model(weights_path: str):
    return YOLO(weights_path)

st.title("Classificação de Imagens (Mamão vs Jiló)")

# Caminho para o modelo treinado
modelo_path = "runs/classify/mamao_Jiló/weights/best.pt"
model = load_model(modelo_path)

uploaded_file = st.file_uploader("Envie uma imagem de mamão ou Jiló", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Imagem enviada", use_container_width=True)

    results = model(image, verbose=False)

    if not results or results[0].probs is None:
        st.error("Erro: Modelo não retornou probabilidades. Verifique se está usando um modelo .pt de classificação.")
    else:
        names = results[0].names
        probs_tensor = results[0].probs.data

        if isinstance(probs_tensor, torch.Tensor):
            probs_tensor = probs_tensor.squeeze()
        else:
            probs_tensor = torch.tensor(probs_tensor).squeeze()

        topk = min(2, probs_tensor.numel())
        values, indices = torch.topk(probs_tensor, k=topk)

        st.subheader("🔎 Resultado da classificação")
        for i in range(topk):
            idx = int(indices[i].item())
            score = float(values[i].item())
            st.write(f"**{names[idx]}** — {score*100:.2f}%")
