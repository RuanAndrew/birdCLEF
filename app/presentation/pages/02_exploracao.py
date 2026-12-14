from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, load_csv, render_footer, render_header, render_takeaway

render_header(
    "exploracao",
    "Entendimento dos dados",
    "Exploração: qualidade, classes e autoria",
    "A análise exploratória ajuda a identificar desequilíbrios e características que afetam "
    "a estratégia de preparação, treinamento e avaliação.",
)

selected = load_csv(METADATA_DIR, "selected_metadata.csv")
if selected is None:
    st.info(
        "Os gráficos serão preenchidos com os metadados selecionados pelo notebook "
        "após copiar `selected_metadata.csv` para `artifacts/presentation/metadata/`."
    )
else:
    if "primary_label" in selected and "filename" in selected:
        counts = (
            selected.groupby("primary_label")["filename"]
            .nunique()
            .sort_values(ascending=True)
            .rename("Gravações")
            .to_frame()
        )
        st.subheader("Quantidade de gravações por espécie")
        st.bar_chart(
            counts,
            horizontal=True,
            height=460,
            x_label="Gravações",
            alt="Número de gravações disponíveis para cada espécie selecionada",
        )

    c1, c2 = st.columns(2)
    if "rating" in selected:
        ratings = pd.to_numeric(selected["rating"], errors="coerce").dropna()
        with c1:
            st.subheader("Avaliações das gravações selecionadas")
            rating_counts = (
                ratings.round(1).value_counts().sort_index().rename("Gravações").to_frame()
            )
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
            st.bar_chart(
                author_counts,
                horizontal=True,
                height=460,
                x_label="Autores distintos",
            )

st.subheader("O que precisa ser tratado")
issues = [
    ("Qualidade variável", "O campo `rating` permite aplicar um critério mínimo de qualidade."),
    ("Distribuição desigual", "A quantidade de gravações por espécie não é uniforme."),
    ("Durações diferentes", "Uma gravação pode gerar quantidades distintas de segmentos."),
    ("Autoria", "Gravações do mesmo autor não devem atravessar treino, validação e teste."),
]
for title, detail in issues:
    with st.expander(title):
        st.write(detail)

render_takeaway(
    "A preparação não pode tratar cada linha como uma amostra independente: é preciso "
    "controlar qualidade, diferenças entre classes e a relação entre gravações do mesmo autor."
)
render_footer("exploracao")
