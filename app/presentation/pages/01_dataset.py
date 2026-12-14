from __future__ import annotations

import streamlit as st

from presentation.common import METADATA_DIR, load_csv, render_footer, render_header, render_takeaway

render_header(
    "dataset",
    "Entendimento dos dados",
    "BirdCLEF 2024: o conjunto de dados",
    "O experimento utiliza gravações sonoras de aves acompanhadas de metadados que identificam "
    "a espécie principal e descrevem características da gravação.",
)

left, right = st.columns([1.1, 0.9])
with left:
    st.subheader("Como os dados chegam ao projeto")
    st.markdown(
        """
        **Dois componentes são utilizados:**

        - `train_audio/`: arquivos de áudio das gravações.
        - `train_metadata.csv`: uma linha de metadados por gravação.

        O notebook associa cada linha ao arquivo de áudio correspondente por meio de `filename`.
        """
    )
with right:
    st.subheader("Campos usados diretamente")
    st.table(
        [
            {"Campo": "filename", "Uso": "Localizar a gravação de áudio"},
            {"Campo": "primary_label", "Uso": "Rótulo da espécie principal"},
            {"Campo": "rating", "Uso": "Filtro de qualidade"},
            {"Campo": "author", "Uso": "Agrupamento para divisão sem sobreposição"},
        ]
    )

st.subheader("Unidade de análise")
st.write(
    "A unidade original é a gravação, não um espectrograma. Uma mesma gravação pode gerar "
    "vários segmentos de cinco segundos durante a preparação. Por isso, o projeto preserva "
    "o nome do arquivo de origem para reunir as previsões desses segmentos posteriormente."
)

selected = load_csv(METADATA_DIR, "selected_metadata.csv")
if selected is not None:
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Gravações no recorte", f"{selected['filename'].nunique():,}")
    col_b.metric("Classes", f"{selected['primary_label'].nunique():,}")
    author_column = "author_group" if "author_group" in selected.columns else "author"
    col_c.metric("Grupos de autoria", f"{selected[author_column].nunique():,}")
    st.caption("Contagens calculadas a partir de `selected_metadata.csv`, gerado pelo notebook.")
else:
    st.info(
        "Depois da execução final do Colab, esta página apresentará as contagens reais "
        "do recorte selecionado."
    )

render_takeaway(
    "O metadado conecta a espécie e a autoria ao arquivo de áudio; essa relação é mantida "
    "ao longo da preparação para permitir avaliação por gravação."
)
render_footer("dataset")
