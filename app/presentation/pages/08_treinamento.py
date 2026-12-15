from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import METADATA_DIR, RESULTS_DIR, load_csv, load_json, render_footer, render_header, render_missing_artifact, render_takeaway

render_header(
    "treinamento",
    "Modelagem",
    "Treinamento e comparação de três técnicas",
    "A etapa de modelagem compara dois classificadores clássicos com uma rede convolucional. "
    "A seleção de configuração e de técnica utiliza o F1 Macro por gravação na validação.",
)

st.subheader("Por que foram utilizadas três técnicas?")
st.info(
    "O roteiro inicial previa cinco técnicas. Durante o desenvolvimento, o volume de dados "
    "processados — 73.612 segmentos, sendo 48.229 no treino — e o tempo elevado exigido pelos "
    "treinamentos da rede convolucional tornaram inviável concluir cinco fluxos experimentais "
    "com treinamento, ajuste e avaliação comparáveis dentro dos recursos e do prazo disponíveis. "
    "A limitação foi discutida com o professor e, para concluir a comparação dentro do prazo e "
    "dos recursos disponíveis, o escopo experimental foi concentrado em três técnicas: "
    "Regressão Logística, Linear SVM e CompactBirdCNN. A redução priorizou experimentos completos e comparáveis; "
    "não são atribuídos resultados a técnicas que não foram executadas."
)

summary = load_json(METADATA_DIR, "selection_summary.json")
if summary:
    partitions = summary.get("partitions", {})
    train_chunks = int(partitions.get("train", {}).get("chunks", 48_229))
    val_chunks = int(partitions.get("validation", {}).get("chunks", 9_511))
    test_chunks = int(partitions.get("test", {}).get("chunks", 15_872))
else:
    train_chunks, val_chunks, test_chunks = 48_229, 9_511, 15_872

m1, m2, m3, m4 = st.columns(4)
m1.metric("Chunks de treino", f"{train_chunks:,}")
m2.metric("Chunks de validação", f"{val_chunks:,}")
m3.metric("Chunks de teste", f"{test_chunks:,}")
m4.metric("Total de chunks", f"{train_chunks + val_chunks + test_chunks:,}")

planned_col, executed_col = st.columns(2)
planned_col.metric("Técnicas previstas inicialmente", "5")
executed_col.metric("Técnicas efetivamente comparadas", "3")

st.subheader("Técnicas e representações")
methods = pd.DataFrame(
    [
        {
            "Técnica": "Regressão Logística multinomial",
            "Abordagem": "Classificador linear clássico",
            "Entrada": "256 atributos: média e desvio-padrão das 128 bandas Mel",
        },
        {
            "Técnica": "Linear SVM",
            "Abordagem": "Classificador linear de margem",
            "Entrada": "Os mesmos 256 atributos usados pela Regressão Logística",
        },
        {
            "Técnica": "CompactBirdCNN",
            "Abordagem": "Rede neural convolucional 2D",
            "Entrada": "Mel Spectrogram: 1 × 128 × 313 por segmento",
        },
    ]
)
st.dataframe(methods, hide_index=True, use_container_width=True)

st.subheader("Configurações e busca de hiperparâmetros")
search = load_csv(RESULTS_DIR, "hyperparameter_search.csv")
if search is None:
    render_missing_artifact("hyperparameter_search.csv", "experimento de comparação")
else:
    expected = {
        "technique", "config_label", "validation_f1_macro", "validation_accuracy",
        "train_seconds", "selected_in_technique",
    }
    if expected.issubset(search.columns):
        search_view = search.copy()
        search_view = search_view.rename(
            columns={
                "technique": "Técnica",
                "config_label": "Configuração",
                "validation_f1_macro": "F1 Macro · validação",
                "validation_accuracy": "Accuracy · validação",
                "train_seconds": "Treino (s)",
                "converged": "Convergiu",
                "selected_in_technique": "Melhor da técnica",
                "selected_overall": "Melhor resultado geral",
            }
        )
        display_columns = [
            col for col in [
                "Técnica", "Configuração", "F1 Macro · validação", "Accuracy · validação",
                "Treino (s)", "Convergiu", "Melhor da técnica", "Melhor resultado geral",
            ] if col in search_view.columns
        ]
        numeric = [col for col in ["F1 Macro · validação", "Accuracy · validação", "Treino (s)"] if col in search_view]
        search_view[numeric] = search_view[numeric].round(4)
        st.dataframe(search_view[display_columns], hide_index=True, use_container_width=True)

        selected_rows = search[search["selected_in_technique"].astype(str).str.lower().isin({"true", "1"})]
        if not selected_rows.empty:
            selected_view = selected_rows[["technique", "config_label", "validation_f1_macro"]].rename(
                columns={
                    "technique": "Técnica",
                    "config_label": "Configuração selecionada",
                    "validation_f1_macro": "F1 Macro · validação",
                }
            )
            st.markdown("**Melhor configuração de cada técnica**")
            st.dataframe(selected_view.round(4), hide_index=True, use_container_width=True)
    else:
        st.warning("O CSV da busca não possui todas as colunas esperadas para exibição.")
        st.dataframe(search, use_container_width=True)

st.subheader("Parâmetros da CompactBirdCNN")
cnn_params = pd.DataFrame(
    [
        ("Otimizador", "AdamW"),
        ("Batch size", "64"),
        ("Épocas máximas", "25"),
        ("Early stopping", "paciência de 5 épocas"),
        ("Configuração A", "learning rate = 0,001 · weight decay = 0,0001"),
        ("Configuração B", "learning rate = 0,0003 · weight decay = 0,0001"),
        ("Configuração C", "learning rate = 0,001 · weight decay = 0,001"),
    ],
    columns=["Parâmetro", "Configuração"],
)
st.dataframe(cnn_params, hide_index=True, use_container_width=True)

history = load_csv(RESULTS_DIR, "cnn_config_A_history.csv")
if history is None:
    history = load_csv(RESULTS_DIR, "training_history.csv")
if history is not None:
    st.subheader("Histórico da configuração selecionada da CNN")
    if "epoch" in history.columns:
        history = history.set_index("epoch")
    loss_columns = [col for col in ["train_loss", "validation_loss"] if col in history.columns]
    f1_columns = [
        col for col in ["validation_recording_f1_macro", "validation_chunk_f1_macro"]
        if col in history.columns
    ]
    if loss_columns:
        st.markdown("**Loss por época**")
        st.line_chart(history[loss_columns], y_label="Loss")
    if f1_columns:
        st.markdown("**F1 Macro na validação**")
        st.line_chart(history[f1_columns], y_label="F1 Macro")
else:
    st.caption("O histórico por época será exibido quando o CSV da configuração A for copiado.")

st.subheader("Protocolo de seleção")
st.write(
    "Os modelos clássicos usam o mesmo vetor de 256 atributos e um `StandardScaler` "
    "ajustado somente com o treino. A contribuição das classes e das gravações é ponderada "
    "por segmento. Para as três técnicas, as saídas dos segmentos são agregadas por gravação; "
    "o F1 Macro por gravação na validação é o critério primário."
)
st.caption(
    "A busca foi limitada a três valores de C por classificador clássico e três configurações "
    "da CNN. Houve uma execução por configuração, com semente 2024; não foram calculadas "
    "médias ou desvios-padrão entre sementes."
)

render_takeaway(
    "A comparação preserva uma referência linear probabilística, uma referência linear baseada "
    "em margem e uma CNN que aprende padrões espaço-temporais diretamente dos espectrogramas. "
    "A configuração vencedora é escolhida pela validação, não pelo conjunto de teste."
)
render_footer("treinamento")
