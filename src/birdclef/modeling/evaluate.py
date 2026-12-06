"""Métricas por chunk e por gravação e persistência dos resultados."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from birdclef.config import METRICS_DIR


def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:
    """Calcula métricas multiclasse, incluindo macro-F1 sobre a união de labels."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if len(y_true) == 0:
        raise ValueError("Não é possível avaliar um conjunto vazio.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true e y_pred possuem tamanhos diferentes.")

    labels_union = np.union1d(y_true, y_pred)
    labels_supported = np.unique(y_true)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_union,
        average="macro",
        zero_division=0,
    )
    _, _, f1_macro_supported, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_supported,
        average="macro",
        zero_division=0,
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_union,
        average="weighted",
        zero_division=0,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "f1_macro_supported": float(f1_macro_supported),
        "f1_weighted": float(f1_weighted),
        "samples": int(len(y_true)),
        "classes_supported": int(len(labels_supported)),
        "classes_in_union": int(len(labels_union)),
    }


def aggregate_scores_by_recording(
    y_true: np.ndarray,
    scores: np.ndarray,
    recording_names: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Média os scores dos chunks de cada gravação, mantendo a ordem de aparição."""
    y_true = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float32)
    recording_names = np.asarray(recording_names, dtype=object)

    if len(y_true) != len(scores) or len(y_true) != len(recording_names):
        raise ValueError("y_true, scores e recording_names possuem tamanhos diferentes.")
    if scores.ndim != 2:
        raise ValueError(f"Scores devem ter shape (amostras, classes); recebido {scores.shape}")

    unique_recordings = pd.unique(recording_names)
    aggregated_true: list[int] = []
    aggregated_scores: list[np.ndarray] = []

    for filename in unique_recordings:
        indices = np.flatnonzero(recording_names == filename)
        labels = np.unique(y_true[indices])
        if len(labels) != 1:
            raise ValueError(
                f"A gravação {filename!r} possui mais de um rótulo: {labels}"
            )
        aggregated_true.append(int(labels[0]))
        aggregated_scores.append(scores[indices].mean(axis=0))

    scores_by_recording = np.vstack(aggregated_scores)
    predicted_by_recording = scores_by_recording.argmax(axis=1).astype(np.int64)
    return (
        np.asarray(aggregated_true, dtype=np.int64),
        predicted_by_recording,
        scores_by_recording,
        np.asarray(unique_recordings, dtype=object),
    )


def evaluate_scores(
    model_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    recording_names: np.ndarray,
) -> dict[str, Any]:
    """Calcula métricas por chunk e por gravação a partir dos scores por classe."""
    scores = np.asarray(scores)
    if scores.ndim != 2:
        raise ValueError("scores deve ter shape (amostras, classes).")
    chunk_predictions = scores.argmax(axis=1).astype(np.int64)
    chunk_metrics = calculate_metrics(y_true, chunk_predictions)

    recording_true, recording_pred, recording_scores, unique_recordings = (
        aggregate_scores_by_recording(y_true, scores, recording_names)
    )
    recording_metrics = calculate_metrics(recording_true, recording_pred)

    return {
        "model": model_name,
        "chunk": chunk_metrics,
        "recording": recording_metrics,
        "chunk_predictions": chunk_predictions,
        "recording_true": recording_true,
        "recording_predictions": recording_pred,
        "recording_scores": recording_scores,
        "recording_names": unique_recordings,
    }


def save_evaluation(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    recording_names: np.ndarray,
    species_names: list[str],
    output_dir: Path = METRICS_DIR,
) -> dict[str, Any]:
    """Salva métricas, relatórios, matrizes de confusão e previsões em CSV/JSON."""
    result = evaluate_scores(model_name, y_true, scores, recording_names)
    safe_name = model_name.lower().replace(" ", "_").replace("/", "_")
    split_result_dir = Path(output_dir) / split_name
    split_result_dir.mkdir(parents=True, exist_ok=True)

    metrics_payload = {
        "model": model_name,
        "split": split_name,
        "chunk": result["chunk"],
        "recording": result["recording"],
    }
    with (split_result_dir / f"{safe_name}_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(metrics_payload, file, ensure_ascii=False, indent=2)

    chunk_true = np.asarray(y_true, dtype=np.int64)
    chunk_pred = result["chunk_predictions"]
    recording_true = result["recording_true"]
    recording_pred = result["recording_predictions"]

    chunk_labels = np.union1d(chunk_true, chunk_pred)
    chunk_report = classification_report(
        chunk_true,
        chunk_pred,
        labels=chunk_labels,
        target_names=[species_names[index] for index in chunk_labels],
        output_dict=True,
        zero_division=0,
    )
    with (split_result_dir / f"{safe_name}_chunk_classification_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(chunk_report, file, ensure_ascii=False, indent=2)

    recording_labels = np.union1d(recording_true, recording_pred)
    recording_report = classification_report(
        recording_true,
        recording_pred,
        labels=recording_labels,
        target_names=[species_names[index] for index in recording_labels],
        output_dict=True,
        zero_division=0,
    )
    with (split_result_dir / f"{safe_name}_recording_classification_report.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(recording_report, file, ensure_ascii=False, indent=2)

    n_classes = len(species_names)
    labels_all = np.arange(n_classes)
    cm_chunk = confusion_matrix(chunk_true, chunk_pred, labels=labels_all)
    pd.DataFrame(cm_chunk, index=species_names, columns=species_names).to_csv(
        split_result_dir / f"{safe_name}_chunk_confusion_matrix.csv",
        encoding="utf-8-sig",
    )
    cm_recording = confusion_matrix(recording_true, recording_pred, labels=labels_all)
    pd.DataFrame(cm_recording, index=species_names, columns=species_names).to_csv(
        split_result_dir / f"{safe_name}_recording_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    chunk_predictions = pd.DataFrame({
        "filename": recording_names,
        "true_id": chunk_true,
        "predicted_id": chunk_pred,
        "true_species": [species_names[index] for index in chunk_true],
        "predicted_species": [species_names[index] for index in chunk_pred],
    })
    chunk_predictions.to_csv(
        split_result_dir / f"{safe_name}_chunk_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    recording_predictions = pd.DataFrame({
        "filename": result["recording_names"],
        "true_id": recording_true,
        "predicted_id": recording_pred,
        "true_species": [species_names[index] for index in recording_true],
        "predicted_species": [species_names[index] for index in recording_pred],
        "correct": recording_true == recording_pred,
    })
    recording_predictions.to_csv(
        split_result_dir / f"{safe_name}_recording_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return result
