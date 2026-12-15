from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, load_csv, render_footer, render_header, render_takeaway

render_header(
    "exploracao",
    "Entendimento dos dados",
    "Exploração: qualidade, classes e autoria",
    "A análise exploratória parte dos metadados originais e identifica desequilíbrios, "
    "variação de qualidade e características que afetam a preparação e a avaliação.",
)

original_distribution = load_csv(METADATA_DIR, "original_class_distribution.csv")
selected = load_csv(METADATA_DIR, "selected_metadata.csv")

if original_distribution is not None and {"primary_label", "recordings"}.issubset(original_distribution.columns):
    st.subheader("Distribuição original por espécie")
    st.caption(
        "Visão da base original antes do filtro de qualidade e da seleção do recorte experimental. "
        "A página seguinte detalha como essa base foi reduzida."
    )
    top_species = original_distribution.sort_values("recordings", ascending=False).head(25)
    st.bar_chart(
        top_species.set_index("primary_label")["recordings"].sort_values(),
        horizontal=True,
        height=560,
        x_label="Gravações",
    )
    metric1, metric2 = st.columns(2)
    metric1.metric("Gravações nos metadados originais", f"{int(original_distribution['recordings'].sum()):,}")
    metric2.metric("Espécies com registros", f"{original_distribution['primary_label'].nunique():,}")
elif selected is not None and {"primary_label", "filename"}.issubset(selected.columns):
    counts = (
        selected.groupby("primary_label")["filename"]
        .nunique()
        .sort_values(ascending=True)
        .rename("Gravações")
        .to_frame()
    )
    st.subheader("Distribuição do recorte selecionado")
    st.bar_chart(counts, horizontal=True, height=460, x_label="Gravações")
else:
    st.info(
        "A distribuição original será exibida quando `original_class_distribution.csv` "
        "for copiado para `artifacts/presentation/metadata/`."
    )

if selected is not None:
    c1, c2 = st.columns(2)
    if "rating" in selected:
        ratings = pd.to_numeric(selected["rating"], errors="coerce").dropna()
        with c1:
            st.subheader("Avaliações das gravações selecionadas")
            rating_counts = ratings.round(1).value_counts().sort_index().rename("Gravações").to_frame()
            st.bar_chart(rating_counts, x_label="Rating", y_label="Gravações")

    author_col = "author_group" if "author_group" in selected else "author"
    if author_col in selected and "primary_label" in selected:
        with c2:
            st.subheader("Autores por espécie")
            author_counts = (
                selected.groupby("primary_label")[author_col]
                .nunique()
                .sort_values(ascending=True)
                .rename("Autores")
                .to_frame()
            )
            st.bar_chart(author_counts, horizontal=True, height=460, x_label="Autores distintos")
else:
    st.info("Os gráficos de rating e autoria dependem de `selected_metadata.csv`.")

st.subheader("Aspectos que orientam a preparação")
issues = [
    ("Qualidade variável", "O campo `rating` permite aplicar um critério mínimo de qualidade."),
    ("Distribuição desigual", "A quantidade de gravações por espécie não é uniforme."),
    ("Durações diferentes", "Uma gravação pode gerar quantidades distintas de segmentos."),
    ("Autoria", "Gravações do mesmo autor devem permanecer na mesma partição."),
]
for title, detail in issues:
    with st.expander(title):
        st.write(detail)

render_takeaway(
    "A análise exploratória mostra por que o pré-processamento precisa controlar qualidade, "
    "desequilíbrio entre espécies, duração e dependência entre gravações do mesmo autor."
)
render_footer("exploracao")
