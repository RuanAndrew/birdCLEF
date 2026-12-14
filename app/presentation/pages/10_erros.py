from __future__ import annotations

import pandas as pd
import streamlit as st

from presentation.common import RESULTS_DIR, load_csv, render_footer, render_header, render_missing_artifact, render_takeaway

render_header(
    "erros",
    "Avaliação",
    "Análise de erros e limitações",
    "A matriz de confusão permite localizar pares de espécies que o classificador confunde. "
    "A análise deve ser feita com os resultados do teste do experimento final.",
)

confusion = load_csv(RESULTS_DIR, "test_confusion_matrix.csv")
if confusion is None:
    render_missing_artifact("test_confusion_matrix.csv")
else:
    if confusion.columns[0].startswith("Unnamed"):
        confusion = confusion.set_index(confusion.columns[0])
    else:
        confusion = confusion.set_index(confusion.columns[0])
    confusion.index = confusion.index.astype(str)
    confusion.columns = confusion.columns.astype(str)
    confusion = confusion.apply(pd.to_numeric, errors="coerce").fillna(0)

    st.subheader("Matriz de confusão")
    st.caption("Linhas representam a espécie real; colunas representam a espécie prevista.")
    styled_confusion = (
        confusion.style
        .background_gradient(cmap="Blues", axis=None)
        .format("{:.0f}")
    )
    st.dataframe(styled_confusion, use_container_width=True)

    records = []
    for real_species in confusion.index:
        for predicted_species in confusion.columns:
            errors = int(confusion.loc[real_species, predicted_species])
            if real_species != predicted_species and errors > 0:
                records.append({
                    "Espécie real": real_species,
                    "Espécie prevista": predicted_species,
                    "Erros": errors,
                })
    if records:
        top_errors = pd.DataFrame(records).sort_values("Erros", ascending=False).head(15)
        st.subheader("Confusões mais frequentes")
        st.dataframe(top_errors, hide_index=True, use_container_width=True)
    else:
        st.success("Nenhuma confusão fora da diagonal foi encontrada nesta matriz.")

figure_path = RESULTS_DIR / "final_diagnostics.png"
if figure_path.is_file():
    st.subheader("Curvas de treinamento e F1 por espécie")
    st.image(str(figure_path), use_container_width=True)

st.subheader("Como interpretar os erros")
st.write(
    "Uma confusão pode estar relacionada a padrões acústicos semelhantes, variação entre "
    "gravações, qualidade do áudio ou limitações do recorte de dados. A matriz aponta onde "
    "investigar; sozinha, ela não comprova a causa biológica ou acústica do erro."
)

render_takeaway(
    "A análise de erros transforma a métrica agregada em diagnóstico: identifica classes "
    "mais difíceis e orienta hipóteses de melhoria sem tratar correlação como causa comprovada."
)
render_footer("erros")
