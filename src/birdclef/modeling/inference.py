"""Inferência de gravações completas com a CompactBirdCNN."""

from __future__ import annotations

from itertools import islice
from typing import Any

import numpy as np
import torch
from torch import nn

from birdclef.features.spectrogram import (
    extract_normalized_mel,
    split_audio_into_chunks,
)


def _batched(iterable, batch_size: int):
    iterator = iter(iterable)
    while batch := list(islice(iterator, batch_size)):
        yield batch


def predict_recording(
    *,
    audio: np.ndarray,
    sample_rate: int,
    model: nn.Module,
    class_names: list[str],
    feature_config: dict[str, Any],
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Classifica uma gravação e agrega as probabilidades dos seus segmentos.

    O protocolo reproduz o treinamento: chunks não sobrepostos, padding do
    último chunk quando ele atinge a duração mínima configurada, extração Mel
    compartilhada com o pipeline e média das probabilidades no nível da gravação.
    """
    if not class_names:
        raise ValueError("A lista de classes está vazia.")
    if batch_size <= 0:
        raise ValueError("batch_size precisa ser maior que zero.")
    expected_sample_rate = int(feature_config["sample_rate"])
    if int(sample_rate) != expected_sample_rate:
        raise ValueError(
            f"O áudio precisa estar em {expected_sample_rate} Hz; recebido {sample_rate} Hz. "
            "Utilize read_audio_bytes para decodificar e reamostrar o arquivo."
        )

    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("A gravação deve ser uma forma de onda mono não vazia.")
    if not np.isfinite(waveform).all():
        raise ValueError("A gravação contém valores não finitos.")

    chunk_iterator = split_audio_into_chunks(waveform, feature_config)
    all_probabilities: list[np.ndarray] = []
    chunk_predictions: list[int] = []
    num_chunks = 0

    model.eval()
    with torch.inference_mode():
        for chunk_batch in _batched(chunk_iterator, batch_size):
            # O notebook persiste cada Mel como float16 nos shards. Aplicamos
            # a mesma quantização antes de retornar a float32 para a CNN.
            mel_batch = np.stack(
                [extract_normalized_mel(item[1], feature_config) for item in chunk_batch],
                axis=0,
            ).astype(np.float16).astype(np.float32)
            inputs = torch.from_numpy(mel_batch[:, np.newaxis, :, :]).to(
                device=device,
                dtype=torch.float32,
            )
            logits = model(inputs)
            probabilities = torch.softmax(logits.float(), dim=1).cpu().numpy()

            all_probabilities.append(probabilities)
            chunk_predictions.extend(probabilities.argmax(axis=1).astype(int).tolist())
            num_chunks += len(chunk_batch)

    if num_chunks == 0:
        minimum = float(feature_config.get("min_valid_chunk_seconds", 0.0))
        raise ValueError(
            "Nenhum segmento válido foi encontrado. A gravação pode ser menor "
            f"que a duração mínima de {minimum:g} segundo(s)."
        )

    probabilities_by_chunk = np.concatenate(all_probabilities, axis=0)
    mean_probabilities = probabilities_by_chunk.mean(axis=0)
    if len(mean_probabilities) != len(class_names):
        raise RuntimeError(
            "A saída do modelo não corresponde à quantidade de classes configuradas."
        )

    order = np.argsort(-mean_probabilities, kind="stable")
    ranking = [
        {
            "species": str(class_names[index]),
            "probability": float(mean_probabilities[index]),
        }
        for index in order
    ]

    unique, counts = np.unique(np.asarray(chunk_predictions, dtype=np.int64), return_counts=True)
    chunk_prediction_counts = {
        str(class_names[int(index)]): int(count)
        for index, count in zip(unique, counts, strict=True)
    }
    # Inclui classes sem segmentos classificados para manter uma leitura estável.
    for class_name in class_names:
        chunk_prediction_counts.setdefault(str(class_name), 0)

    return {
        "ranking": ranking,
        "num_chunks": int(num_chunks),
        "duration_seconds": float(len(waveform) / expected_sample_rate),
        "chunk_prediction_counts": chunk_prediction_counts,
        "chunk_probabilities": probabilities_by_chunk,
        "mean_probabilities": mean_probabilities,
    }
