from __future__ import annotations

import streamlit as st

from presentation.common import render_footer, render_header, render_takeaway

render_header(
    "audio",
    "Preparação dos dados",
    "Pré-processamento do áudio",
    "As gravações originais podem variar em taxa de amostragem, número de canais e duração. "
    "A etapa padroniza o sinal antes de gerar as representações usadas pela CNN.",
)

st.subheader("Fluxo aplicado a cada gravação")
flow = [
    ("Áudio original", "Arquivo da gravação BirdCLEF"),
    ("Leitura", "Decodificação para vetor de amostras float32"),
    ("Mono", "Média dos canais quando o arquivo tem mais de um canal"),
    ("32 kHz", "Reamostragem quando a taxa original é diferente da taxa-alvo"),
    ("Segmentação", "Janelas não sobrepostas de 5 segundos"),
    ("Tratamento final", "Padding para segmentos finais válidos; descarte se houver menos de 1 segundo"),
]
cols = st.columns(3)
for index, (title, detail) in enumerate(flow):
    with cols[index % 3]:
        st.markdown(f"### {index + 1}. {title}")
        st.write(detail)

st.subheader("Por que dividir em segmentos?")
st.write(
    "A rede recebe entradas de dimensão fixa. A segmentação permite transformar gravações "
    "com durações variadas em exemplos de cinco segundos. Como vários segmentos podem vir "
    "do mesmo arquivo, o nome da gravação é preservado para agregar suas previsões."
)

st.subheader("Regras para o último segmento")
left, right = st.columns(2)
with left:
    st.markdown("**Segmento final com 1 a menos de 5 segundos**")
    st.write("É completado com zeros até atingir cinco segundos.")
with right:
    st.markdown("**Segmento final com menos de 1 segundo**")
    st.write("É descartado para evitar entrada muito curta no modelo.")

render_takeaway(
    "O pré-processamento padroniza o formato de entrada sem alterar a unidade de avaliação: "
    "a predição final continua sendo calculada por gravação."
)
render_footer("audio")
