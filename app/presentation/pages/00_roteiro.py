from __future__ import annotations

import streamlit as st

from presentation.common import PAGE_OBJECTS, render_footer, render_header, render_takeaway

render_header(
    "roteiro",
    "Visão geral",
    "BirdCLEF 2024: classificação de vocalizações de aves",
    "O projeto percorre as etapas de Mineração de Dados, da compreensão das gravações "
    "à comparação experimental de três técnicas de classificação e à demonstração de inferência.",
)

st.subheader("Objetivo do projeto")
st.write(
    "Construir e avaliar modelos capazes de atribuir uma gravação de áudio a uma das "
    "20 espécies selecionadas no recorte experimental do BirdCLEF 2024. Cada gravação "
    "é segmentada e representada por espectrogramas Mel; duas abordagens clássicas "
    "também utilizam atributos estatísticos extraídos desses espectrogramas."
)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Dados**")
    st.write("7.288 gravações selecionadas nos metadados; 7.287 com segmentos válidos.")
with col2:
    st.markdown("**Comparação**")
    st.write("Regressão Logística, Linear SVM e CompactBirdCNN.")
with col3:
    st.markdown("**Resultado**")
    st.write("A CompactBirdCNN obteve o maior F1 Macro por gravação na validação.")

st.subheader("Percurso da apresentação")
columns = st.columns(2)
roadmap = [
    ("1. Entendimento dos dados", "Dataset, metadados, qualidade, classes e autoria."),
    ("2. Preparação", "Seleção, transformação do áudio, Mel Spectrograms e divisão por autor."),
    ("3. Modelagem", "Três técnicas, atributos clássicos, arquitetura CNN e busca limitada."),
    ("4. Avaliação", "Comparação na validação, métricas no teste e análise de erros."),
    ("5. Implantação", "Aplicação Streamlit para inferência com o modelo selecionado."),
]
for index, (title, detail) in enumerate(roadmap):
    with columns[index % 2]:
        st.markdown(f"**{title}**")
        st.write(detail)

st.subheader("Acompanhe as etapas")
for page_id in [
    "dataset", "exploracao", "selecao", "audio", "mel", "divisao",
    "arquitetura", "treinamento", "avaliacao", "erros", "implantacao",
]:
    st.page_link(
        PAGE_OBJECTS[page_id],
        label=PAGE_OBJECTS[page_id].title,
        icon=PAGE_OBJECTS[page_id].icon,
    )

render_takeaway(
    "A CompactBirdCNN foi a melhor técnica no critério principal de validação; "
    "a apresentação também mostra os baselines clássicos, as configurações testadas "
    "e as limitações do protocolo experimental."
)
render_footer("roteiro")
