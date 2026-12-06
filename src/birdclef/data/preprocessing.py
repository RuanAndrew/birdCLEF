"""Limpeza, codificação de classes e divisão dos metadados por gravação."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from birdclef.config import AUDIO_DIR, MIN_RATING, RANDOM_STATE
from birdclef.data.loading import resolve_audio_path


def clean_metadata(
    dataframe: pd.DataFrame,
    audio_dir: Path = AUDIO_DIR,
    min_rating: float = MIN_RATING,
    verify_files: bool = True,
) -> pd.DataFrame:
    """Limpa metadados, aplica rating mínimo e remove arquivos inexistentes.

    Caminhos absolutos não são adicionados ao DataFrame, para que os CSVs de
    split possam ser reutilizados em outras máquinas.
    """
    required = {"filename", "rating", "primary_label"}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing)}")

    clean = dataframe.copy()
    clean["rating"] = pd.to_numeric(clean["rating"], errors="coerce")
    clean = clean.dropna(subset=["filename", "rating", "primary_label"]).copy()
    clean["filename"] = clean["filename"].astype(str).str.strip()
    clean["primary_label"] = clean["primary_label"].astype(str).str.strip()
    clean = clean[
        clean["filename"].ne("") & clean["primary_label"].ne("")
    ].copy()
    clean = clean.loc[clean["rating"] >= float(min_rating)].copy()
    clean = clean.drop_duplicates(subset="filename", keep="first").copy()

    if verify_files:
        exists = clean["filename"].map(
            lambda name: resolve_audio_path(name, audio_dir).is_file()
        )
        clean = clean.loc[exists].copy()

    clean = clean.reset_index(drop=True)
    if clean.empty:
        raise ValueError("Nenhuma gravação permaneceu após a limpeza.")
    return clean


def encode_labels(
    dataframe: pd.DataFrame,
    label_column: str = "primary_label",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cria IDs determinísticos para as classes, em ordem alfabética."""
    if label_column not in dataframe:
        raise ValueError(f"Coluna de classe ausente: {label_column}")

    result = dataframe.copy()
    classes = sorted(result[label_column].dropna().astype(str).unique().tolist())
    label_to_id = {label: index for index, label in enumerate(classes)}
    result["label_id"] = result[label_column].astype(str).map(label_to_id).astype(int)
    return result, label_to_id


def split_metadata_by_species(
    dataframe: pd.DataFrame,
    validation_size: float,
    test_size: float,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """Divide gravações por espécie, mantendo classes raras somente no treino.

    A função espera que o DataFrame já possua a coluna `label_id`, obtida por
    `encode_labels`. Cada gravação é atribuída a exatamente um split.
    """
    required = {"filename", "primary_label", "label_id"}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(
            f"Colunas obrigatórias ausentes: {sorted(missing)}. "
            "Execute encode_labels() antes do split."
        )

    if (
        validation_size <= 0
        or test_size <= 0
        or validation_size + test_size >= 1
    ):
        raise ValueError(
            "VALIDATION_SIZE e TEST_SIZE devem ser positivos e somar menos que 1."
        )

    if dataframe["filename"].duplicated().any():
        raise ValueError("O DataFrame contém filename duplicado antes do split.")

    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    train_only_classes: list[str] = []

    for species_index, (species, group) in enumerate(
        dataframe.groupby("primary_label", sort=True)
    ):
        group = group.sample(
            frac=1,
            random_state=random_state + species_index,
        ).reset_index(drop=True)
        n_records = len(group)

        if n_records < 3:
            train_parts.append(group)
            train_only_classes.append(str(species))
            continue

        n_test = max(1, int(round(n_records * test_size)))
        n_validation = max(1, int(round(n_records * validation_size)))

        while n_test + n_validation > n_records - 1:
            if n_test >= n_validation and n_test > 1:
                n_test -= 1
            elif n_validation > 1:
                n_validation -= 1
            else:
                break

        test_group = group.iloc[:n_test].copy()
        validation_group = group.iloc[n_test:n_test + n_validation].copy()
        train_group = group.iloc[n_test + n_validation:].copy()

        if train_group.empty or validation_group.empty or test_group.empty:
            raise RuntimeError(
                f"Split inválido para a espécie {species!r} com {n_records} gravações."
            )

        train_parts.append(train_group)
        validation_parts.append(validation_group)
        test_parts.append(test_group)

    train_split = pd.concat(train_parts, ignore_index=True)
    validation_split = (
        pd.concat(validation_parts, ignore_index=True)
        if validation_parts else dataframe.iloc[0:0].copy()
    )
    test_split = (
        pd.concat(test_parts, ignore_index=True)
        if test_parts else dataframe.iloc[0:0].copy()
    )

    train_split = train_split.sample(frac=1, random_state=random_state + 100).reset_index(drop=True)
    validation_split = validation_split.sample(
        frac=1, random_state=random_state + 200
    ).reset_index(drop=True)
    test_split = test_split.sample(frac=1, random_state=random_state + 300).reset_index(drop=True)

    train_files = set(train_split["filename"].astype(str))
    validation_files = set(validation_split["filename"].astype(str))
    test_files = set(test_split["filename"].astype(str))

    if not train_files.isdisjoint(validation_files):
        raise AssertionError("Há gravações compartilhadas entre treino e validação.")
    if not train_files.isdisjoint(test_files):
        raise AssertionError("Há gravações compartilhadas entre treino e teste.")
    if not validation_files.isdisjoint(test_files):
        raise AssertionError("Há gravações compartilhadas entre validação e teste.")
    if train_files | validation_files | test_files != set(dataframe["filename"].astype(str)):
        raise AssertionError("A união dos splits difere do conjunto de entrada.")

    return train_split, validation_split, test_split, train_only_classes


def audit_author_overlap(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    author_column: str = "author",
) -> pd.DataFrame:
    """Retorna a quantidade de autores compartilhados entre pares de splits."""
    frames = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }
    if any(author_column not in frame.columns for frame in frames.values()):
        raise ValueError(f"Coluna de autor ausente: {author_column}")

    author_sets = {
        name: set(frame[author_column].dropna().astype(str))
        for name, frame in frames.items()
    }
    comparisons = []
    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        overlap = author_sets[left] & author_sets[right]
        comparisons.append({
            "split_a": left,
            "split_b": right,
            "overlapping_authors": len(overlap),
        })
    return pd.DataFrame(comparisons)


def save_splits(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
    split_dir: Path,
) -> None:
    """Salva os três CSVs sem persistir caminhos absolutos de áudio."""
    split_dir = Path(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("train", train_df),
        ("validation", validation_df),
        ("test", test_df),
    ):
        output = frame.drop(columns=["audio_path"], errors="ignore")
        output.to_csv(split_dir / f"{name}_metadata.csv", index=False)
