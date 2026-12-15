from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, RESULTS_DIR, load_csv, load_json, render_footer, render_header, render_missing_artifact, render_takeaway

render_header(
    "erros",
    "Avaliação",
    "Análise de erros e desempenho por espécie",
    "A análise detalha as classes com menor desempenho e os pares de espécies mais confundidos "
    "pelo modelo selecionado na validação.",
)

config = load_json(METADATA_DIR, "comparison_config.json") or {}
selected = config.get("selected_overall", {})
selected_id = selected.get("technique_id", "compact_bird_cnn")
selected_name = selected.get("technique", "CompactBirdCNN")

per_species = load_csv(RESULTS_DIR, "per_species_f1_test.csv")
if per_species is not None and "species" in per_species.columns:
    st.subheader("F1 Macro por espécie · comparação no teste")
    model_columns = [
        col for col in [
            "f1_logistic_regression", "f1_linear_svm", "f1_compact_bird_cnn"
        ] if col in per_species.columns
    ]
    if model_columns:
        labels = {
            "f1_logistic_regression": "Regressão Logística",
            "f1_linear_svm": "Linear SVM",
            "f1_compact_bird_cnn": "CompactBirdCNN",
        }
        chart = per_species.set_index("species")[model_columns].rename(columns=labels)
        selected_column = f"f1_{selected_id}"
        if selected_column in per_species.columns:
            chart = chart.loc[per_species.set_index("species")[selected_column].sort_values().index]
        st.bar_chart(chart, horizontal=True, height=620, x_label="F1-score")

        table = per_species.copy()
        table = table.rename(columns=labels).rename(columns={"support": "Gravações no teste", "species": "Espécie"})
        st.dataframe(table.round(3), hide_index=True, use_container_width=True)

        if selected_column in per_species.columns:
            weakest = per_species.loc[per_species[selected_column].idxmin()]
            strongest = per_species.loc[per_species[selected_column].idxmax()]
            left, right = st.columns(2)
            left.metric("Menor F1 · " + str(weakest["species"]), f"{float(weakest[selected_column]):.3f}")
            right.metric("Maior F1 · " + str(strongest["species"]), f"{float(strongest[selected_column]):.3f}")
else:
    st.info("A comparação de F1 por espécie será exibida quando `per_species_f1_test.csv` for copiado.")

confusion_image = RESULTS_DIR / f"confusion_matrix_{selected_id}_test.png"
if confusion_image.is_file():
    st.subheader(f"Matriz de confusão · {selected_name} no teste")
    st.image(str(confusion_image), use_container_width=True)
else:
    st.caption("A matriz de confusão será exibida quando a figura gerada pelo notebook for copiada.")

confusions = load_csv(RESULTS_DIR, f"top_confusions_{selected_id}_test.csv")
if confusions is not None:
    st.subheader("Confusões mais frequentes")
    st.caption("Linhas são espécies verdadeiras; colunas são as espécies previstas.")
    st.dataframe(confusions.head(15), hide_index=True, use_container_width=True)
else:
    legacy_confusion = load_csv(RESULTS_DIR, "test_confusion_matrix.csv")
    if legacy_confusion is not None:
        if legacy_confusion.columns[0].startswith("Unnamed"):
            legacy_confusion = legacy_confusion.set_index(legacy_confusion.columns[0])
        else:
            legacy_confusion = legacy_confusion.set_index(legacy_confusion.columns[0])
        st.subheader("Matriz de confusão · resultado legado da CNN")
        st.dataframe(legacy_confusion, use_container_width=True)
    else:
        render_missing_artifact(f"top_confusions_{selected_id}_test.csv", "experimento de comparação")

st.subheader("Como interpretar os erros")
st.write(
    "Uma confusão pode estar relacionada a padrões acústicos semelhantes, variação entre "
    "gravações, qualidade do áudio ou limitações do recorte de dados. A matriz aponta onde "
    "investigar; sozinha, não comprova a causa biológica ou acústica do erro."
)

render_takeaway(
    "A análise por espécie complementa a métrica agregada: revela classes em que o modelo "
    "selecionado tem maior dificuldade e orienta hipóteses para experimentos futuros, "
    "sem transformar associações em explicações causais."
)
render_footer("erros")
