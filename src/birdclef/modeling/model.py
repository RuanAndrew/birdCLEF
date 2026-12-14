from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class CompactConvBlock(nn.Module):
    """Bloco convolucional idêntico ao utilizado no notebook de treinamento."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Dropout2d(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompactBirdCNN(nn.Module):
    """CNN compacta de três blocos convolucionais."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            CompactConvBlock(1, 16, 0.05),
            CompactConvBlock(16, 32, 0.08),
            CompactConvBlock(32, 64, 0.10),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


def _safe_torch_load(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    """Carrega checkpoint de pesos; prefere o modo restrito do PyTorch recente."""
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except TypeError:
        # Compatibilidade com versões antigas do PyTorch sem o argumento weights_only.
        checkpoint = torch.load(checkpoint_path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError("O checkpoint precisa conter um dicionário de pesos e metadados.")
    return checkpoint


def load_artifacts(
    checkpoint_path: str | Path,
    config_path: str | Path,
    *,
    checkpoint_mtime: float | None = None,
    config_mtime: float | None = None,
) -> tuple[nn.Module, list[str], dict[str, Any], torch.device, dict[str, Any]]:
    """Carrega arquitetura, pesos e configuração de inferência."""
    del checkpoint_mtime, config_mtime  # usados como chave de cache no Streamlit
    checkpoint_path = Path(checkpoint_path)
    config_path = Path(config_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint não encontrado: {checkpoint_path}")
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuração de inferência não encontrada: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    class_names = config.get("class_names")
    feature_config = config.get("feature_config")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("inference_config.json não contém uma lista válida de class_names.")
    if not isinstance(feature_config, dict):
        raise ValueError("inference_config.json não contém feature_config válido.")

    required_feature_keys = {
        "sample_rate",
        "chunk_seconds",
        "min_valid_chunk_seconds",
        "n_mels",
        "n_fft",
        "hop_length",
        "fmin",
        "fmax",
        "top_db",
    }
    missing_keys = required_feature_keys - set(feature_config)
    if missing_keys:
        raise ValueError(f"Parâmetros ausentes em feature_config: {sorted(missing_keys)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = _safe_torch_load(checkpoint_path, device)

    checkpoint_classes = checkpoint.get("class_names")

    if not isinstance(checkpoint_classes, list):
        raise ValueError(
            "O checkpoint não contém uma lista válida de class_names."
        )

    if list(checkpoint_classes) != list(class_names):
        raise ValueError(
            "A ordem ou quantidade de classes no checkpoint "
            "diverge do inference_config.json."
        )

    num_classes = int(checkpoint.get("num_classes", -1))

    if num_classes != len(class_names):
        raise ValueError(
            f"Número de classes inconsistente: "
            f"checkpoint={num_classes}, configuração={len(class_names)}."
        )

    model = CompactBirdCNN(num_classes=num_classes).to(device)
    state_dict = checkpoint.get("model_state_dict")
    if not isinstance(state_dict, dict):
        raise ValueError("O checkpoint não contém 'model_state_dict'.")

    model.load_state_dict(state_dict, strict=True)
    model.eval()

    return model, list(class_names), feature_config, device, checkpoint
