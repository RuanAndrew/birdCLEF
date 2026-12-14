from __future__ import annotations

import streamlit as st

from presentation.common import METADATA_DIR, load_csv, render_footer, render_header, render_takeaway

render_header(
    "selecao",
    "Preparação dos dados",
    "Limpeza e seleção do recorte experimental",
    "Antes de extrair características, o notebook remove registros incompletos ou duplicados "
    "e seleciona um conjunto de classes com volume mínimo de gravações.",
)

st.subheader("Regras de limpeza")
steps = [
    ("1", "Conversão e validação", "`rating` é convertido para valor numérico; registros sem filename, primary_label ou rating são removidos."),
    ("2", "Filtro de qualidade", "São mantidas gravações com `rating >= 3.5`."),
    ("3", "Duplicatas", "Cada filename é mantido uma única vez."),
    ("4", "Elegibilidade das classes", "A espécie precisa ter pelo menos 100 gravações elegíveis."),
    ("5", "Limite do experimento", "São selecionadas até 20 espécies, com no máximo 400 gravações por espécie."),
]
for number, title, detail in steps:
    left, right = st.columns([0.12, 0.88])
    left.markdown(f"## {number}")
    with right:
        st.markdown(f"**{title}**")
        st.write(detail)

selected = load_csv(METADATA_DIR, "selected_metadata.csv")
if selected is not None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Gravações selecionadas", f"{selected['filename'].nunique():,}")
    c2.metric("Espécies", f"{selected['primary_label'].nunique():,}")
    c3.metric("Rating mínimo", "3,5")
    st.subheader("Volume final por espécie")
    counts = (
        selected.groupby("primary_label")["filename"]
        .nunique()
        .sort_values(ascending=True)
        .rename("Gravações")
        .to_frame()
    )
    st.bar_chart(counts, horizontal=True, height=460, x_label="Gravações")
else:
    st.info("As contagens finais aparecerão após a execução do notebook e a cópia dos metadados.")

st.subheader("Tratamento de autoria ausente")
st.write(
    "Quando o autor está ausente ou não é identificável, o notebook atribui à gravação "
    "um grupo exclusivo baseado no próprio filename. Assim, registros sem autoria conhecida "
    "não são agrupados artificialmente como se fossem do mesmo autor."
)

render_takeaway(
    "O recorte final é definido por critérios reprodutíveis: qualidade mínima, elegibilidade "
    "por classe e limite explícito de volume por espécie."
)
render_footer("selecao")
