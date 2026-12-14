from __future__ import annotations

from pathlib import Path

import streamlit as st

PAGES_DIR = Path(__file__).resolve().parent / "pages"

PAGE_DEFINITIONS = [
    ("roteiro", "00_roteiro.py", "Visão geral", "", "visao-geral"),
    ("dataset", "01_dataset.py", "Dataset BirdCLEF", "", "dataset"),
    ("exploracao", "02_exploracao.py", "Exploração dos dados", "", "exploracao"),
    ("selecao", "03_selecao.py", "Limpeza e seleção", "", "selecao"),
    ("audio", "04_audio.py", "Pré-processamento de áudio", "", "audio"),
    ("mel", "05_mel.py", "Mel Spectrograms", "", "mel-spectrograms"),
    ("divisao", "06_divisao.py", "Divisão por autor", "", "divisao"),
    ("arquitetura", "07_arquitetura.py", "Arquitetura CNN", "", "arquitetura"),
    ("treinamento", "08_treinamento.py", "Treinamento", "", "treinamento"),
    ("avaliacao", "09_avaliacao.py", "Avaliação", "", "avaliacao"),
    ("erros", "10_erros.py", "Análise de erros", "", "analise-de-erros"),
    ("implantacao", "11_implantacao.py", "Implantação", "", "implantacao"),
]

PAGE_OBJECTS = {
    page_id: st.Page(
        str(PAGES_DIR / filename),
        title=title,
        icon=icon,
        url_path=url_path,
        default=(index == 0),
    )
    for index, (page_id, filename, title, icon, url_path) in enumerate(PAGE_DEFINITIONS)
}

PAGE_ORDER = [item[0] for item in PAGE_DEFINITIONS]
PAGE_TITLES = {item[0]: item[2] for item in PAGE_DEFINITIONS}
PAGE_ICONS = {item[0]: item[3] for item in PAGE_DEFINITIONS}

SECTIONS = {
    "Roteiro": ["roteiro"],
    "Entendimento dos dados": ["dataset", "exploracao"],
    "Preparação dos dados": ["selecao", "audio", "mel", "divisao"],
    "Modelagem": ["arquitetura", "treinamento"],
    "Avaliação": ["avaliacao", "erros"],
    "Implantação": ["implantacao"],
}
