from __future__ import annotations

import streamlit as st
from birdclef.modeling.model import CompactBirdCNN
from presentation.common import ROOT, load_json, render_footer, render_header, render_takeaway

render_header(
    "arquitetura",
    "Modelagem",
    "CompactBirdCNN: arquitetura do classificador",
    "A rede convolucional extrai padrões locais no eixo tempo-frequência e combina essas "
    "representações para produzir uma pontuação para cada espécie.",
)

st.subheader("Fluxo da arquitetura")
blocks = [
    ("Entrada", "1 × 128 × 313", "Um canal, 128 bandas Mel e 313 frames"),
    ("Bloco convolucional 1", "1 → 16 canais", "Conv2D · BatchNorm · ReLU · MaxPool · Dropout 0,05"),
    ("Bloco convolucional 2", "16 → 32 canais", "Conv2D · BatchNorm · ReLU · MaxPool · Dropout 0,08"),
    ("Bloco convolucional 3", "32 → 64 canais", "Conv2D · BatchNorm · ReLU · MaxPool · Dropout 0,10"),
    ("Pooling global", "64 × 1 × 1", "Adaptive Average Pooling"),
    ("Classificador", "64 → número de classes", "Flatten · Dropout 0,30 · Linear"),
]
for i, (name, dims, detail) in enumerate(blocks):
    st.markdown(f"**{i + 1}. {name} — `{dims}`**")
    st.write(detail)
    if i < len(blocks) - 1:
        st.markdown("↓")

inference_config = load_json(ROOT / "artifacts", "inference_config.json")
class_names = inference_config.get("class_names") if inference_config else None
num_classes = len(class_names) if class_names else 20
model = CompactBirdCNN(num_classes=num_classes)
parameter_count = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
col1, col2 = st.columns(2)
col1.metric("Parâmetros treináveis", f"{parameter_count:,}")
col2.metric("Saídas do classificador", f"{num_classes}")

if not class_names:
    st.caption(
        "A contagem acima utiliza 20 saídas como referência da configuração do experimento. "
        "Quando o inference_config.json estiver disponível, a página usará o número efetivo de classes."
    )

render_takeaway(
    "A CompactBirdCNN transforma cada matriz Mel em uma representação compacta de 64 "
    "características e produz os logits das classes selecionadas."
)
render_footer("arquitetura")
