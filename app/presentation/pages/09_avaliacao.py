from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, RESULTS_DIR, load_csv, load_json, render_footer, render_header, render_missing_artifact, render_takeaway

render_header(
    "avaliacao",
    "Avaliação",
    "Comparação dos modelos e desempenho no teste",
    "As configurações são selecionadas pela validação. O conjunto de teste apresenta a "
    "avaliação final retrospectiva dos três modelos congelados.",
)

validation = load_csv(RESULTS_DIR, "model_comparison_validation.csv")
test = load_csv(RESULTS_DIR, "model_comparison_test.csv")
config = load_json(METADATA_DIR, "comparison_config.json")

if validation is not None and test is not None:
    selected = (config or {}).get("selected_overall", {})
    selected_name = selected.get("technique", "CompactBirdCNN")
    selected_config = selected.get("config_id", "A")

    st.subheader("Modelo selecionado pela validação")
    c1, c2, c3 = st.columns(3)
    c1.metric("Técnica selecionada", selected_name)
    c2.metric("Configuração", str(selected_config))
    selected_row = validation[
        (validation.get("technique_id", pd.Series(index=validation.index, dtype=str)) == selected.get("technique_id"))
    ]
    selected_f1 = float(selected_row.iloc[0]["validation_f1_macro"]) if not selected_row.empty else float(validation["validation_f1_macro"].max())
    c3.metric("F1 Macro · validação", f"{selected_f1:.4f}")

    st.subheader("Melhor configuração de cada técnica · validação")
    validation_columns = [
        ("technique", "Técnica"),
        ("config_label", "Configuração"),
        ("validation_f1_macro", "F1 Macro"),
        ("validation_accuracy", "Accuracy"),
        ("validation_precision_macro", "Precisão Macro"),
        ("validation_recall_macro", "Revocação Macro"),
    ]
    validation_view = validation[[source for source, _ in validation_columns if source in validation.columns]].rename(
        columns={source: label for source, label in validation_columns}
    )
    st.dataframe(validation_view.round(4), hide_index=True, use_container_width=True)

    chart_path = RESULTS_DIR / "model_comparison.png"
    if chart_path.is_file():
        st.image(str(chart_path), caption="Comparação do F1 Macro e da accuracy por gravação", use_container_width=True)

    st.subheader("Avaliação no conjunto de teste · por gravação")
    test_columns = [
        ("technique", "Técnica"),
        ("config_id", "Configuração"),
        ("test_f1_macro", "F1 Macro"),
        ("test_accuracy", "Accuracy"),
        ("test_precision_macro", "Precisão Macro"),
        ("test_recall_macro", "Revocação Macro"),
    ]
    test_view = test[[source for source, _ in test_columns if source in test.columns]].rename(
        columns={source: label for source, label in test_columns}
    )
    st.dataframe(test_view.round(4), hide_index=True, use_container_width=True)

    chunk_columns = [
        ("technique", "Técnica"),
        ("test_chunk_f1_macro", "F1 Macro · chunk"),
        ("test_chunk_accuracy", "Accuracy · chunk"),
    ]
    available_chunk_columns = [source for source, _ in chunk_columns if source in test.columns]
    if len(available_chunk_columns) > 1:
        st.subheader("Métricas complementares · por segmento")
        chunk_view = test[available_chunk_columns].rename(
            columns={source: label for source, label in chunk_columns}
        )
        st.dataframe(chunk_view.round(4), hide_index=True, use_container_width=True)

    st.caption(
        f"Partição de teste: {int(test['recordings'].iloc[0]):,} gravações por técnica. "
        "A métrica principal do projeto é o F1 Macro por gravação; as métricas por chunk "
        "são complementares e não substituem a avaliação por gravação."
        if "recordings" in test.columns
        else "A métrica principal do projeto é o F1 Macro por gravação."
    )

    evaluation_design = str((config or {}).get("evaluation_design", "")).lower()
    if "retrospectiva" in evaluation_design or "já foi consultado" in evaluation_design:
        st.warning(
            "Ressalva metodológica: o teste da configuração A da CompactBirdCNN já havia sido "
            "consultado na execução original. Portanto, esta comparação é retrospectiva; "
            "não se afirma que o teste tenha permanecido historicamente intocado até esta etapa. "
            "A escolha das configurações e da técnica vencedora foi baseada na validação."
        )
else:
    metrics = load_json(RESULTS_DIR, "test_metrics.json")
    if metrics is not None:
        st.info("Os artefatos da comparação de três técnicas ainda não foram copiados. Exibindo o resultado legado da CNN enquanto isso.")
        recording = metrics.get("recording_metrics", {})
        chunks = metrics.get("chunk_metrics", {})
        col1, col2, col3 = st.columns(3)
        if "f1_macro" in recording:
            col1.metric("F1 Macro · gravação", f"{recording['f1_macro']:.4f}")
        if "accuracy" in recording:
            col2.metric("Accuracy · gravação", f"{recording['accuracy']:.4f}")
        col3.metric("Gravações no teste", f"{metrics.get('recordings', 0):,}")
        chunk_col1, chunk_col2 = st.columns(2)
        if "f1_macro" in chunks:
            chunk_col1.metric("F1 Macro · chunk", f"{chunks['f1_macro']:.4f}")
        if "accuracy" in chunks:
            chunk_col2.metric("Accuracy · chunk", f"{chunks['accuracy']:.4f}")
    else:
        render_missing_artifact("model_comparison_validation.csv e model_comparison_test.csv", "experimento de comparação")

render_takeaway(
    "A CompactBirdCNN obteve o maior F1 Macro por gravação na validação (0,7473) e no teste "
    "(0,7741). A conclusão se limita às 20 espécies e às partições avaliadas; não representa "
    "a cobertura integral das 182 espécies do conjunto original."
)
render_footer("avaliacao")
