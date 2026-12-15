from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, load_csv, load_json, render_footer, render_header, render_takeaway

render_header(
    "selecao",
    "Preparação dos dados",
    "Limpeza e seleção do recorte experimental",
    "Os metadados são limpos, filtrados por qualidade e usados para selecionar as espécies "
    "com volume suficiente para uma comparação supervisionada.",
)

st.subheader("Regras de limpeza e seleção")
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

summary = load_json(METADATA_DIR, "selection_summary.json")
selected_distribution = load_csv(METADATA_DIR, "selected_class_distribution.csv")
selected_metadata = load_csv(METADATA_DIR, "selected_metadata.csv")

if summary is not None:
    original = summary.get("original", {})
    quality = summary.get("quality_filter", {})
    eligibility = summary.get("eligibility", {})
    selection = summary.get("selection", {})
    partitions = summary.get("partitions", {})

    st.subheader("Redução do conjunto de dados")
    c1, c2, c3 = st.columns(3)
    c1.metric("Metadados originais", f"{int(original.get('unique_recordings', 0)):,}")
    c2.metric("Após limpeza e rating ≥ 3,5", f"{int(quality.get('recordings_after_filter', 0)):,}")
    c3.metric("Gravações selecionadas", f"{int(selection.get('selected_recordings', 0)):,}")

    c4, c5 = st.columns(2)
    c4.metric("Espécies elegíveis (≥ 100 gravações)", f"{int(eligibility.get('eligible_species', 0)):,}")
    c5.metric("Espécies no experimento", f"{int(selection.get('selected_species', 0)):,}")

    if partitions:
        usable_recordings = sum(int(item.get("recordings_with_chunks", 0)) for item in partitions.values())
        selected_recordings = int(selection.get("selected_recordings", 0))
        st.caption(
            f"Gravações com segmentos válidos: {usable_recordings:,} de {selected_recordings:,}. "
            "Uma gravação de 0,626 s permaneceu nos metadados e na partição por autor, "
            "mas foi documentadamente excluída dos modelos por não atingir o mínimo de 1 s."
        )

    if selection.get("reproduced_selection_matches_saved") is True:
        st.success("A seleção reproduzida a partir dos critérios coincide com a seleção salva na execução original.")
    elif selection.get("reproduced_selection_matches_saved") is False:
        st.warning("A seleção reproduzida não coincidiu integralmente com a seleção salva; consultar os registros do notebook.")

if selected_distribution is not None and {"primary_label", "recordings"}.issubset(selected_distribution.columns):
    st.subheader("Distribuição final por espécie")
    counts = (
        selected_distribution.set_index("primary_label")["recordings"]
        .sort_values(ascending=True)
        .rename("Gravações")
        .to_frame()
    )
    st.bar_chart(counts, horizontal=True, height=520, x_label="Gravações")
elif selected_metadata is not None and {"primary_label", "filename"}.issubset(selected_metadata.columns):
    counts = (
        selected_metadata.groupby("primary_label")["filename"]
        .nunique().sort_values(ascending=True).rename("Gravações").to_frame()
    )
    st.subheader("Distribuição final por espécie")
    st.bar_chart(counts, horizontal=True, height=520, x_label="Gravações")
else:
    st.info("As contagens finais aparecerão após copiar os artefatos de metadados do Colab.")

st.subheader("Tratamento de autoria ausente")
st.write(
    "Quando o autor está ausente ou não é identificável, o notebook atribui à gravação "
    "um grupo exclusivo baseado no próprio filename. Assim, registros sem autoria conhecida "
    "não são agrupados artificialmente como se fossem do mesmo autor."
)

render_takeaway(
    "O recorte final contém 20 espécies e 7.288 gravações nos metadados. "
    "Após a exclusão documentada de uma gravação curta, 7.287 gravações com segmentos "
    "válidos foram utilizadas pelos modelos."
)
render_footer("selecao")
