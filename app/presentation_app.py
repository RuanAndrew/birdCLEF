from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="BirdCLEF 2024 | Apresentação",
    page_icon="🐦",
    layout="wide",
    initial_sidebar_state="expanded",
)

from presentation.navigation import PAGE_OBJECTS, SECTIONS  # noqa: E402

page = st.navigation(list(PAGE_OBJECTS.values()), position="hidden")

with st.sidebar:
    st.title("🐦 BirdCLEF 2024")
    st.caption("Classificação de espécies de aves por áudio")
    st.divider()

    for section_title, page_ids in SECTIONS.items():
        st.markdown(f"**{section_title}**")
        for page_id in page_ids:
            st.page_link(
                PAGE_OBJECTS[page_id],
                label=PAGE_OBJECTS[page_id].title,
                icon=PAGE_OBJECTS[page_id].icon,
                use_container_width=True,
            )

    st.divider()
    st.caption("Site de apoio à exposição oral · Aplicação de classificação em `app.py`")

page.run()
