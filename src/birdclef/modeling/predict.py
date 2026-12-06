"""Funções de inferência para os modelos BirdCLEF."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def run_cnn_inference(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Retorna rótulos, probabilidades softmax e loss média do DataLoader."""
    model.eval()
    total_loss = 0.0
    total_items = 0
    all_true: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    with torch.no_grad():
        for inputs, labels in loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            probabilities = torch.softmax(logits, dim=1)

            batch_size = labels.size(0)
            total_loss += float(loss.item()) * batch_size
            total_items += batch_size
            all_true.append(labels.cpu().numpy())
            all_probabilities.append(probabilities.cpu().numpy())

    if not all_true:
        raise ValueError("DataLoader de inferência vazio.")

    y_true = np.concatenate(all_true).astype(np.int64)
    scores = np.concatenate(all_probabilities).astype(np.float32)
    return y_true, scores, total_loss / max(total_items, 1)


def predict_svm_scores(model, features: np.ndarray) -> np.ndarray:
    """Obtém decision scores do LinearSVC com shape (amostras, classes)."""
    scores = np.asarray(model.decision_function(features))
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    return scores.astype(np.float32, copy=False)
