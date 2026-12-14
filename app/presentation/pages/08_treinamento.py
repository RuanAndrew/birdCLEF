from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import RESULTS_DIR, load_csv, render_footer, render_header, render_takeaway

render_header(
    "treinamento",
    "Modelagem",
    "Treinamento e seleção do checkpoint",
    "O treinamento otimiza a classificação dos segmentos, mas a seleção do melhor checkpoint "
    "considera o desempenho agregado por gravação na validação.",
)

st.subheader("Configuração do treinamento")
params = [
    ("Loss", "CrossEntropyLoss"),
    ("Otimizador", "AdamW"),
    ("Learning rate", "0,001"),
    ("Weight decay", "0,0001"),
    ("Batch size", "64"),
    ("Máximo de épocas", "25"),
    ("Early stopping", "5 épocas sem melhora"),
]
st.table([{"Parâmetro": key, "Configuração": value} for key, value in params])

st.subheader("Estratégia de amostragem")
st.write(
    "O `WeightedRandomSampler` atribui pesos para equilibrar a contribuição esperada das "
    "espécies e das gravações dentro de cada espécie. Isso reduz a influência de classes "
    "e gravações que geram muitos segmentos."
)

st.subheader("Critério de seleção")
st.write(
    "Ao final de cada época, as probabilidades dos segmentos de validação são agregadas por "
    "gravação. O checkpoint é salvo quando o F1 Macro por gravação melhora. O early stopping "
    "interrompe o processo quando não há melhora pelo número configurado de épocas."
)

history = load_csv(RESULTS_DIR, "training_history.csv")
if history is None:
    st.info("As curvas reais de treinamento serão exibidas após copiar `training_history.csv` do Colab.")
else:
    if "epoch" in history:
        history = history.set_index("epoch")
    loss_columns = [name for name in ["train_loss", "validation_loss"] if name in history.columns]
    if loss_columns:
        st.markdown("**Loss por época**")
        st.line_chart(history[loss_columns], y_label="Loss")
    f1_columns = [name for name in ["validation_recording_f1_macro", "validation_chunk_f1_macro"] if name in history.columns]
    if f1_columns:
        st.markdown("**F1 Macro na validação**")
        st.line_chart(history[f1_columns], y_label="F1 Macro")
    st.dataframe(history.reset_index(), use_container_width=True)

render_takeaway(
    "A métrica que orienta a escolha do checkpoint é o F1 Macro por gravação na validação, "
    "coerente com a unidade final de predição da aplicação."
)
render_footer("treinamento")
