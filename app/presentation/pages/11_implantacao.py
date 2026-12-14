from __future__ import annotations

import streamlit as st

from presentation.common import ROOT, render_footer, render_header, render_takeaway

render_header(
    "implantacao",
    "Implantação",
    "Do checkpoint à aplicação Streamlit",
    "A etapa final disponibiliza o classificador em uma interface que recebe um áudio, "
    "executa o pré-processamento e retorna o ranking de espécies previstas.",
)

st.subheader("Fluxo de inferência")
steps = [
    ("1. Entrada", "Usuário envia OGG, WAV, FLAC ou AIFF."),
    ("2. Preparação", "Leitura, conversão para mono, reamostragem e geração de segmentos Mel."),
    ("3. Modelo", "O checkpoint treinado é carregado na arquitetura CompactBirdCNN."),
    ("4. Agregação", "As probabilidades dos segmentos são combinadas pela média por gravação."),
    ("5. Saída", "A interface apresenta a classe mais provável e o ranking de probabilidades."),
]
for title, detail in steps:
    with st.expander(title, expanded=True):
        st.write(detail)

st.subheader("Separação das duas aplicações")
left, right = st.columns(2)
with left:
    st.markdown("**Aplicação de classificação**")
    st.code("streamlit run app/app.py", language="bash")
    st.write("É o produto demonstrável: recebe gravações e executa a inferência.")
with right:
    st.markdown("**Site da apresentação oral**")
    st.code("streamlit run app/presentation_app.py", language="bash")
    st.write("Organiza a narrativa técnica em páginas e lê resultados exportados pelo Colab.")

st.subheader("Artefatos necessários")
st.code(
    "artifacts/\n"
    "├── models/compact_bird_cnn_best.pt\n"
    "├── inference_config.json\n"
    "└── presentation/\n"
    "    ├── metadata/\n"
    "    └── results/",
    language="text",
)
st.write(
    "O checkpoint e o arquivo de configuração precisam vir do mesmo experimento. "
    "As métricas, gráficos e metadados usados pelo site de apresentação são copiados "
    "separadamente para `artifacts/presentation/`."
)

render_takeaway(
    "A implantação fecha o ciclo: o modelo treinado no Colab pode ser usado localmente "
    "por uma interface Streamlit, sem acoplar a aplicação à apresentação oral."
)
render_footer("implantacao")
