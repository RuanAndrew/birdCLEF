from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, load_csv, render_footer, render_header, render_takeaway

render_header(
    "divisao",
    "Preparação dos dados",
    "Divisão em treino, validação e teste por autor",
    "A divisão é realizada no nível de gravação, agrupando registros do mesmo autor. "
    "O objetivo é evitar que a voz, o equipamento ou o estilo de gravação de um mesmo autor "
    "apareça em mais de um conjunto.",
)

st.subheader("Estratégia")
st.write(
    "O notebook utiliza `StratifiedGroupKFold`: as classes são consideradas na estratificação, "
    "enquanto `author_group` define os grupos que não podem ser fragmentados entre conjuntos. "
    "A busca entre diferentes sementes escolhe uma partição próxima às proporções planejadas."
)

split_summary = load_csv(METADATA_DIR, "split_summary.csv")
if split_summary is not None:
    st.subheader("Distribuição efetiva")
    display = split_summary.copy()
    if "share" in display:
        display["share"] = display["share"].map(lambda value: f"{value:.1%}")
    st.dataframe(display, hide_index=True, use_container_width=True)
    if {"split", "recordings", "share"}.issubset(split_summary.columns):
        chart = split_summary.set_index("split")[["share"]]
        st.bar_chart(chart, y_label="Proporção das gravações")
else:
    st.info("A distribuição real por conjunto será exibida após copiar `split_summary.csv` do experimento.")

train = load_csv(METADATA_DIR, "train_metadata.csv")
validation = load_csv(METADATA_DIR, "validation_metadata.csv")
test = load_csv(METADATA_DIR, "test_metadata.csv")
if all(frame is not None for frame in [train, validation, test]):
    required = "author_group"
    if all(required in frame.columns for frame in [train, validation, test]):
        train_authors = set(train[required].astype(str))
        validation_authors = set(validation[required].astype(str))
        test_authors = set(test[required].astype(str))
        overlap = {
            "Treino × validação": len(train_authors & validation_authors),
            "Treino × teste": len(train_authors & test_authors),
            "Validação × teste": len(validation_authors & test_authors),
        }
        st.subheader("Autores compartilhados entre conjuntos")
        st.table([{"Comparação": key, "Autores compartilhados": value} for key, value in overlap.items()])
        if any(overlap.values()):
            st.error("Foi detectada sobreposição de autores nos arquivos copiados.")
        else:
            st.success("Nenhum autor compartilhado entre treino, validação e teste.")
else:
    st.caption("A verificação independente de sobreposição será habilitada ao copiar os três CSVs de divisão.")

render_takeaway(
    "A separação por autor torna a avaliação mais exigente: o teste mede a generalização "
    "para autores que não participaram do treinamento nem da validação."
)
render_footer("divisao")
