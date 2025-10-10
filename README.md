# 🧠 1. Definição do problema

O problema proposto é o **reconhecimento automático de pessoas e veículos em imagens**, utilizando um modelo de visão computacional.  
Essa aplicação é altamente relevante para **monitoramento urbano, segurança pública e controle de tráfego**, pois permite identificar, de forma automatizada, se uma imagem contém pessoas, carros, motos, ônibus, caminhões ou bicicletas.

O objetivo é desenvolver um **classificador de imagens** que receba uma foto enviada pelo usuário e, utilizando técnicas de **aprendizado profundo (deep learning)**, retorne os objetos detectados e suas respectivas classes.

As **classes de saída** do modelo são:

- Pessoa  
- Carro  
- Moto  
- Ônibus  
- Caminhão  
- Bicicleta  

---

# ⚙️ 2. Implementação e funcionamento

Para resolver o problema, foi utilizado o modelo **YOLOv8 (You Only Look Once)**, uma das arquiteturas mais modernas para **detecção e classificação de objetos em imagens**.  
O modelo pré-treinado (`yolov8n.pt`) foi empregado inicialmente, contendo conhecimento sobre **80 categorias** do dataset **COCO**, incluindo pessoas e veículos.  

Em seguida, o modelo foi **refinado através de um novo treinamento**, utilizando um conjunto de **50 mil imagens de veículos**, para aumentar a precisão na detecção e classificação dessas categorias.

O código foi integrado com a biblioteca **Streamlit**, criando uma interface interativa que permite:

1. O envio de uma imagem (JPG, JPEG ou PNG);  
2. A execução automática da detecção pelo modelo YOLO;  
3. A exibição do resultado visual (imagem anotada com caixas delimitadoras) e textual (lista dos objetos detectados).  

Além disso, o sistema **filtra apenas detecções com confiança acima de 50%**, garantindo resultados mais precisos e evitando falsos positivos.

---

# 💡 3. Relevância da aplicação

Essa aplicação pode ser utilizada em diversos contextos, como:

- **Sistemas de monitoramento de segurança**, para identificar presença humana em áreas restritas;  
- **Controle de tráfego urbano**, auxiliando na contagem e classificação de veículos;  
- **Análise de vídeos de vigilância**, automatizando a identificação de pessoas e automóveis;  
- **Ambientes industriais**, para detectar movimentação de pessoas em zonas de risco.  

Por ser baseada em um **modelo de deep learning** já otimizado e refinado com **5 mil imagens de veículos**, a solução é **eficiente, de fácil integração** e **acessível** através de uma interface simples construída com **Streamlit**.
