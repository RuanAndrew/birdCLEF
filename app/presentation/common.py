from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from presentation.navigation import PAGE_ICONS, PAGE_OBJECTS, PAGE_ORDER, PAGE_TITLES

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROOT = PROJECT_ROOT

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PRESENTATION_ARTIFACTS = ARTIFACTS_DIR / "presentation"

METADATA_DIR = PRESENTATION_ARTIFACTS / "metadata"
RESULTS_DIR = PRESENTATION_ARTIFACTS / "results"

MODELS_DIR = ARTIFACTS_DIR / "models"

def load_csv(directory: Path, filename: str) -> pd.DataFrame | None:
    path = directory / filename
    if not path.is_file():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.warning(f"Não foi possível ler `{filename}`: {exc}")
        return None


def load_json(directory: Path, filename: str) -> dict[str, Any] | None:
    path = directory / filename
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)
        return payload if isinstance(payload, dict) else None
    except (OSError, json.JSONDecodeError) as exc:
        st.warning(f"Não foi possível ler `{filename}`: {exc}")
        return None


def render_header(page_id: str, section: str, headline: str, description: str) -> None:
    position = PAGE_ORDER.index(page_id) + 1
    st.caption(f"BIRDCLEF 2024  ·  MINERAÇÃO DE DADOS  ·  {section.upper()}")
    st.title(headline)
    st.write(description)
    st.progress(position / len(PAGE_ORDER), text=f"Etapa {position} de {len(PAGE_ORDER)}")
    st.divider()


def render_takeaway(text: str) -> None:
    st.markdown("**Mensagem principal**")
    st.info(text)


def render_footer(page_id: str) -> None:
    index = PAGE_ORDER.index(page_id)
    previous_id = PAGE_ORDER[index - 1] if index > 0 else None
    next_id = PAGE_ORDER[index + 1] if index < len(PAGE_ORDER) - 1 else None

    left, center, right = st.columns([1, 1, 1])
    with left:
        if previous_id:
            st.page_link(
                PAGE_OBJECTS[previous_id],
                label=f"← {PAGE_TITLES[previous_id]}",
                use_container_width=True,
            )
    with center:
        if page_id != "roteiro":
            st.page_link(
                PAGE_OBJECTS["roteiro"],
                label="Índice da apresentação",
                use_container_width=True,
            )
    with right:
        if next_id:
            st.page_link(
                PAGE_OBJECTS[next_id],
                label=f"{PAGE_TITLES[next_id]} →",
                use_container_width=True,
            )


def render_missing_artifact(filename: str, where: str = "Colab") -> None:
    st.info(
        f"Este conteúdo será preenchido automaticamente quando `{filename}` "
        f"for copiado para `artifacts/presentation/` a partir dos resultados do {where}. "
        "Nenhum valor de experimentos anteriores será reutilizado."
    )


def render_class_distribution(frame: pd.DataFrame, *, height: int = 420) -> None:
    if frame.empty or not {"primary_label", "filename"}.issubset(frame.columns):
        st.warning("Os metadados não possuem as colunas necessárias para este gráfico.")
        return
    counts = (
        frame.groupby("primary_label")["filename"]
        .nunique()
        .sort_values(ascending=True)
        .rename("Gravações")
        .to_frame()
    )
    st.bar_chart(
        counts,
        horizontal=True,
        height=height,
        x_label="Número de gravações",
        alt="Quantidade de gravações selecionadas por classe",
    )


def render_footer_copyright() -> None:
    st.divider()
    st.caption(
        "Material de apoio à apresentação do projeto de Mineração de Dados. "
        "Os detalhes de implementação e os experimentos completos permanecem no notebook Colab."
    )
