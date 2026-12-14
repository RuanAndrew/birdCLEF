from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import RESULTS_DIR, load_json, render_footer, render_footer_copyright, render_header, render_missing_artifact, render_takeaway

render_header(
    "avaliacao",
    "Avaliação",
    "Desempenho no conjunto de teste",
    "A avaliação final utiliza o checkpoint selecionado na validação e um conjunto de teste "
    "separado por autor. As métricas por gravação são a referência principal.",
)

metrics = load_json(RESULTS_DIR, "test_metrics.json")
if metrics is None:
    render_missing_artifact("test_metrics.json")
else:
    recording = metrics.get("recording_metrics", {})
    chunks = metrics.get("chunk_metrics", {})
    col1, col2, col3 = st.columns(3)
    if "f1_macro" in recording:
        col1.metric("F1 Macro · gravação", f"{recording['f1_macro']:.4f}")
    if "accuracy" in recording:
        col2.metric("Accuracy · gravação", f"{recording['accuracy']:.4f}")
    col3.metric("Gravações no teste", f"{metrics.get('recordings', 0):,}")

    st.subheader("Métricas por segmento")
    chunk_col1, chunk_col2 = st.columns(2)
    if "f1_macro" in chunks:
        chunk_col1.metric("F1 Macro · chunk", f"{chunks['f1_macro']:.4f}")
    if "accuracy" in chunks:
        chunk_col2.metric("Accuracy · chunk", f"{chunks['accuracy']:.4f}")

    st.caption(
        f"Modelo: {metrics.get('model', 'não informado')} · "
        f"Época selecionada: {metrics.get('best_epoch', 'não informada')} · "
        f"Segmentos avaliados: {metrics.get('chunks', 'não informado')}"
    )

report = load_json(RESULTS_DIR, "test_classification_report.json")
if report is not None:
    rows = []
    for species, values in report.items():
        if isinstance(values, dict) and "f1-score" in values:
            rows.append({
                "Espécie": species,
                "Precisão": values.get("precision"),
                "Revocação": values.get("recall"),
                "F1-score": values.get("f1-score"),
                "Suporte": values.get("support"),
            })
    if rows:
        species_metrics = pd.DataFrame(rows).sort_values("F1-score", ascending=True)
        st.subheader("Desempenho por espécie")
        st.bar_chart(
            species_metrics.set_index("Espécie")[["F1-score"]],
            horizontal=True,
            height=max(320, len(species_metrics) * 28),
            x_label="F1-score",
        )
        st.dataframe(species_metrics, hide_index=True, use_container_width=True)
else:
    render_missing_artifact("test_classification_report.json")

render_takeaway(
    "O resultado que deve ser apresentado como desempenho final é o obtido no teste "
    "do experimento executado; resultados de pilotos anteriores não são misturados aqui."
)
render_footer("avaliacao")
