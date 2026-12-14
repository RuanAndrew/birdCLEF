from __future__ import annotations

import streamlit as st

from presentation.common import render_footer, render_header, render_takeaway
from presentation.navigation import PAGE_OBJECTS

render_header(
    "roteiro",
    "Abertura",
    "Classificação de espécies de aves por áudio",
    "Um fluxo de Mineração de Dados com gravações sonoras do BirdCLEF 2024, "
    "preparação de sinais, representação por Mel Spectrograms, CNN e avaliação por gravação.",
)

st.subheader("Objetivo do projeto")
st.write(
    "Construir um modelo capaz de atribuir uma gravação de áudio a uma das espécies "
    "presentes no recorte experimental do BirdCLEF 2024. Cada gravação é transformada "
    "em segmentos, representada por espectrogramas Mel e processada por uma rede neural convolucional."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Dados**")
    st.write("Gravações de áudio e metadados de espécie, qualidade e autoria.")
with col2:
    st.markdown("**Modelo**")
    st.write("CompactBirdCNN treinada sobre espectrogramas Mel.")
with col3:
    st.markdown("**Uso**")
    st.write("Aplicação Streamlit para receber uma gravação e apresentar o ranking previsto.")

st.subheader("Percurso da apresentação")
columns = st.columns(2)
roadmap = [
    ("1. Entendimento dos dados", "Dataset, estrutura dos metadados e problemas observados."),
    ("2. Preparação", "Seleção, transformação do áudio, features e divisão por autor."),
    ("3. Modelagem", "Arquitetura da CNN, amostragem e processo de treinamento."),
    ("4. Avaliação", "Métricas no teste e análise das principais confusões."),
    ("5. Implantação", "Inferência em uma aplicação Streamlit separada."),
]
for i, (title, detail) in enumerate(roadmap):
    with columns[i % 2]:
        st.markdown(f"**{title}**")
        st.write(detail)

st.subheader("Acompanhe as etapas")
for page_id in ["dataset", "exploracao", "selecao", "audio", "mel", "divisao", "arquitetura", "treinamento", "avaliacao", "erros", "implantacao"]:
    st.page_link(PAGE_OBJECTS[page_id], label=PAGE_OBJECTS[page_id].title, icon=PAGE_OBJECTS[page_id].icon)

render_takeaway(
    "A apresentação acompanha o ciclo de dados até a aplicação: primeiro entendemos "
    "o áudio e seus metadados, depois construímos a representação, treinamos e avaliamos o classificador."
)
render_footer("roteiro")
