"""Arquiteturas e rotinas de treinamento para SVM e CNN 2D."""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader

from birdclef.config import (
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MODELS_DIR,
    RANDOM_STATE,
    WEIGHT_DECAY,
)


class ConvBlock(nn.Module):
    """Bloco convolucional com BatchNorm, ReLU, pooling e dropout."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BirdCNN(nn.Module):
    """CNN 2D que recebe tensores [batch, 1, n_mels, n_frames]."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError("A CNN requer pelo menos duas classes.")
        self.features = nn.Sequential(
            ConvBlock(1, 32, dropout=0.08),
            ConvBlock(32, 64, dropout=0.12),
            ConvBlock(64, 128, dropout=0.15),
        )
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.40),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def specaugment_batch(
    batch: torch.Tensor,
    max_freq_masks: int = 2,
    max_time_masks: int = 2,
    max_freq_width: int = 12,
    max_time_width: int = 35,
    noise_std: float = 0.015,
) -> torch.Tensor:
    """Aplica mascaramento temporal/frequencial e ruído em [B, 1, F, T]."""
    if batch.ndim != 4:
        raise ValueError("O batch deve ter shape [B, 1, F, T].")
    augmented = batch.clone()
    batch_size, _, n_mels, n_frames = augmented.shape
    freq_positions = torch.arange(n_mels, device=augmented.device).view(1, 1, n_mels, 1)
    time_positions = torch.arange(n_frames, device=augmented.device).view(1, 1, 1, n_frames)

    for _ in range(max_freq_masks):
        widths = torch.randint(
            0, min(max_freq_width, n_mels) + 1,
            (batch_size,), device=augmented.device,
        )
        starts = (
            torch.rand(batch_size, device=augmented.device) * (n_mels - widths + 1)
        ).long()
        keep = (freq_positions < starts.view(-1, 1, 1, 1)) | (
            freq_positions >= (starts + widths).view(-1, 1, 1, 1)
        )
        augmented = augmented * keep

    for _ in range(max_time_masks):
        widths = torch.randint(
            0, min(max_time_width, n_frames) + 1,
            (batch_size,), device=augmented.device,
        )
        starts = (
            torch.rand(batch_size, device=augmented.device) * (n_frames - widths + 1)
        ).long()
        keep = (time_positions < starts.view(-1, 1, 1, 1)) | (
            time_positions >= (starts + widths).view(-1, 1, 1, 1)
        )
        augmented = augmented * keep

    augmented = augmented + torch.randn_like(augmented) * noise_std
    return torch.clamp(augmented, 0.0, 1.0)


def train_svm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_path: Path | None = None,
    c: float = 1.0,
    max_iter: int = 8000,
):
    """Treina e persiste um baseline StandardScaler + LinearSVC."""
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LinearSVC(
            C=c,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            max_iter=max_iter,
        )),
    ])
    model.fit(X_train, y_train)

    if model_path is not None:
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = model_path.with_name(model_path.name + ".tmp")
        joblib.dump(model, temporary)
        os.replace(temporary, model_path)
    return model


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def train_cnn(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    validation_recording_names: np.ndarray,
    optimizer: torch.optim.Optimizer,
    scheduler,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    patience: int = EARLY_STOPPING_PATIENCE,
    checkpoint_path: Path | None = None,
    use_specaugment: bool = True,
    amp_enabled: bool | None = None,
) -> tuple[nn.Module, list[dict[str, float | int]], dict[str, Any]]:
    """Treina a CNN e seleciona o melhor checkpoint pelo F1 de gravação.

    Esta função implementa treinamento e early stopping, mas não substitui o
    mecanismo completo de retomada (estado do otimizador, scheduler e RNG) do
    notebook original. Essa retomada pode ser migrada para cá mantendo o formato
    de checkpoint já utilizado no experimento.
    """
    from birdclef.modeling.evaluate import evaluate_scores
    from birdclef.modeling.predict import run_cnn_inference

    if epochs < 1 or patience < 1:
        raise ValueError("epochs e patience devem ser positivos.")
    if amp_enabled is None:
        amp_enabled = device.type == "cuda"
    amp_enabled = bool(amp_enabled and device.type == "cuda")

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_recording_f1 = -np.inf
    best_validation_loss = np.inf
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    best_payload: dict[str, Any] = {}

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        processed_items = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if use_specaugment:
                inputs = specaugment_batch(inputs)
            optimizer.zero_grad(set_to_none=True)

            if amp_enabled:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(inputs)
                    loss = criterion(logits, labels)
            else:
                logits = model(inputs)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = labels.size(0)
            running_loss += float(loss.detach().item()) * batch_size
            processed_items += batch_size

        train_loss = running_loss / max(processed_items, 1)
        val_true, val_scores, val_loss = run_cnn_inference(
            model, validation_loader, criterion, device
        )
        result = evaluate_scores(
            "BirdCNN", val_true, val_scores, validation_recording_names
        )
        val_chunk_f1 = float(result["chunk"]["f1_macro"])
        val_recording_f1 = float(result["recording"]["f1_macro"])
        learning_rate_used = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step(val_loss)

        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation_loss": float(val_loss),
            "validation_chunk_f1_macro": val_chunk_f1,
            "validation_recording_f1_macro": val_recording_f1,
            "learning_rate": learning_rate_used,
            "epoch_seconds": float(time.time() - epoch_start),
        }
        history.append(row)

        improved = (
            val_recording_f1 > best_recording_f1
            or (
                np.isclose(val_recording_f1, best_recording_f1)
                and val_loss < best_validation_loss
            )
        )
        if improved:
            best_recording_f1 = val_recording_f1
            best_validation_loss = float(val_loss)
            epochs_without_improvement = 0
            best_payload = {
                "model_state_dict": copy.deepcopy(model.state_dict()),
                "best_epoch": epoch,
                "best_validation_recording_f1_macro": best_recording_f1,
                "best_validation_loss": best_validation_loss,
            }
            if checkpoint_path is not None:
                _atomic_torch_save(best_payload, Path(checkpoint_path))
        else:
            epochs_without_improvement += 1

        print(
            f"Época {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | recording_F1={val_recording_f1:.4f}"
        )
        if epochs_without_improvement >= patience:
            print(f"Early stopping após {patience} épocas sem melhora.")
            break

    if not best_payload:
        raise RuntimeError("O treinamento não produziu um checkpoint válido.")
    model.load_state_dict(best_payload["model_state_dict"])
    return model, history, best_payload
