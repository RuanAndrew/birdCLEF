from __future__ import annotations

import streamlit as st

from presentation.common import render_footer, render_header, render_takeaway

render_header(
    "mel",
    "Preparação dos dados",
    "De áudio para Mel Spectrogram",
    "A CNN não recebe diretamente a forma de onda. Cada segmento de cinco segundos é convertido "
    "em uma representação tempo-frequência com escala Mel.",
)

st.subheader("Configuração da extração")
cols = st.columns(4)
cols[0].metric("Sample rate", "32 kHz")
cols[1].metric("Bandas Mel", "128")
cols[2].metric("FFT", "2.048")
cols[3].metric("Hop length", "512")

st.subheader("Etapas")
for title, text in [
    ("1. Espectrograma Mel", "Cálculo da potência espectral em 128 bandas Mel, com FFT de 2048 pontos e hop length de 512."),
    ("2. Escala em decibéis", "Conversão com `power_to_db`, usando a referência do próprio segmento e limite de 80 dB."),
    ("3. Normalização", "Transformação para o intervalo [0, 1] por meio de `(mel_db + 80) / 80`, seguida de clipping."),
    ("4. Dimensão fixa", "A matriz final tem 128 bandas e 313 frames temporais para cada segmento de cinco segundos."),
]:
    with st.expander(title, expanded=True):
        st.write(text)

st.markdown("**Dimensão de uma entrada da CNN**")
st.code("(canal, bandas Mel, frames) = (1, 128, 313)", language="text")
st.write(
    "O eixo vertical representa as bandas de frequência na escala Mel; o eixo horizontal "
    "representa a evolução temporal dentro do segmento. A intensidade codifica a energia "
    "relativa em cada região tempo-frequência."
)

render_takeaway(
    "Cada gravação é convertida em uma sequência de matrizes Mel de dimensão fixa, "
    "compatível com a entrada convolucional bidimensional."
)
render_footer("mel")
