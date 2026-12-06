"""Datasets PyTorch e matrizes de atributos para os modelos."""

from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from birdclef.config import (
    FEATURE_CACHE_DIR,
    MODELS_DIR,
    N_MELS,
    EXPECTED_FRAMES,
    N_MFCC,
    TOP_DB,
)


class NpyShardDataset(Dataset):
    """Dataset PyTorch que lê shards NumPy sob demanda usando mmap."""

    def __init__(
        self,
        split_dir: Path,
        old_to_new_labels: dict[int, int],
    ) -> None:
        self.split_dir = Path(split_dir)
        self.x_files = sorted(self.split_dir.glob("X_*.npy"))
        manifest_path = self.split_dir / "manifest.csv"
        if not self.x_files:
            raise FileNotFoundError(f"Nenhum shard encontrado em {self.split_dir}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifesto ausente: {manifest_path}")

        manifest = pd.read_csv(manifest_path)
        required = {"filename", "shard_index", "row_in_shard"}
        missing = required - set(manifest.columns)
        if missing:
            raise ValueError(f"Colunas ausentes no manifesto: {sorted(missing)}")

        self.cumulative_sizes: list[int] = []
        self.valid_global_indices: list[int] = []
        mapped_labels: list[int] = []
        recording_names: list[str] = []
        offset = 0

        for expected_shard_index, x_file in enumerate(self.x_files):
            try:
                shard_index = int(x_file.stem.split("_")[-1])
            except ValueError as error:
                raise ValueError(f"Nome de shard inválido: {x_file.name}") from error
            if shard_index != expected_shard_index:
                raise ValueError("Os índices dos shards devem ser contínuos a partir de zero.")

            y_file = self.split_dir / x_file.name.replace("X_", "y_", 1)
            if not y_file.is_file():
                raise FileNotFoundError(f"Shard de labels ausente: {y_file}")

            X_mmap = np.load(x_file, mmap_mode="r")
            y = np.load(y_file, mmap_mode="r").astype(np.int64)
            if X_mmap.ndim != 3 or X_mmap.shape[1:] != (N_MELS, EXPECTED_FRAMES):
                raise ValueError(f"Shape inválido em {x_file.name}: {X_mmap.shape}")
            if len(X_mmap) != len(y):
                raise ValueError(f"Quantidade X/y divergente em {x_file.name}")

            shard_manifest = manifest.loc[
                manifest["shard_index"].astype(int) == shard_index
            ].sort_values("row_in_shard")
            if len(shard_manifest) != len(y):
                raise ValueError(f"Manifesto desalinhado para {x_file.name}")
            if shard_manifest["row_in_shard"].astype(int).tolist() != list(range(len(y))):
                raise ValueError(f"row_in_shard inválido em {x_file.name}")

            filenames = shard_manifest["filename"].astype(str).to_numpy()
            valid_mask = np.isin(y, list(old_to_new_labels.keys()))
            for local_index in np.flatnonzero(valid_mask):
                old_label = int(y[local_index])
                self.valid_global_indices.append(offset + int(local_index))
                mapped_labels.append(int(old_to_new_labels[old_label]))
                recording_names.append(str(filenames[local_index]))

            offset += len(y)
            self.cumulative_sizes.append(offset)

        if not self.valid_global_indices:
            raise ValueError(f"Nenhuma amostra com classe treinada em {self.split_dir}")

        self.valid_global_indices = np.asarray(self.valid_global_indices, dtype=np.int64)
        self.labels = np.asarray(mapped_labels, dtype=np.int64)
        self.recording_names = np.asarray(recording_names, dtype=object)
        self._cached_shard_index: int | None = None
        self._cached_X: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.valid_global_indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        global_index = int(self.valid_global_indices[index])
        shard_index = int(
            np.searchsorted(self.cumulative_sizes, global_index, side="right")
        )
        shard_start = 0 if shard_index == 0 else self.cumulative_sizes[shard_index - 1]
        local_index = global_index - shard_start

        if self._cached_shard_index != shard_index:
            self._cached_X = np.load(self.x_files[shard_index], mmap_mode="r")
            self._cached_shard_index = shard_index

        assert self._cached_X is not None
        mel = np.array(self._cached_X[local_index], dtype=np.float32, copy=True)
        return torch.from_numpy(mel).unsqueeze(0), torch.tensor(
            int(self.labels[index]), dtype=torch.long
        )


def count_labels_in_split(
    split_dir: Path,
    num_classes: int,
) -> np.ndarray:
    """Conta chunks por classe a partir dos shards y_*.npy."""
    label_files = sorted(Path(split_dir).glob("y_*.npy"))
    if not label_files:
        raise FileNotFoundError(f"Nenhum shard y_*.npy em {split_dir}")

    counts = np.zeros(num_classes, dtype=np.int64)
    for label_file in label_files:
        labels = np.load(label_file, mmap_mode="r").astype(np.int64)
        counts += np.bincount(labels, minlength=num_classes)[:num_classes]
    return counts


def extract_handcrafted_features(
    mel_normalized: np.ndarray,
    n_mfcc: int = N_MFCC,
    top_db: float = TOP_DB,
) -> np.ndarray:
    """Extrai estatísticas de MFCC, delta-MFCC e bandas Mel."""
    mel_normalized = np.asarray(mel_normalized, dtype=np.float32)
    if mel_normalized.ndim != 2 or not np.isfinite(mel_normalized).all():
        raise ValueError("Mel Spectrogram deve ser uma matriz 2D finita.")

    mel_db = np.clip(mel_normalized, 0.0, 1.0) * top_db - top_db
    mfcc = librosa.feature.mfcc(S=mel_db, n_mfcc=n_mfcc)
    delta_mfcc = librosa.feature.delta(mfcc, order=1)

    features = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        delta_mfcc.mean(axis=1),
        delta_mfcc.std(axis=1),
        mel_normalized.mean(axis=1),
        mel_normalized.std(axis=1),
    ])
    return features.astype(np.float32)


def build_svm_memmap(
    split_name: str,
    split_dir: Path,
    old_to_new_labels: dict[int, int],
    output_dir: Path = MODELS_DIR,
    n_mfcc: int = N_MFCC,
    top_db: float = TOP_DB,
) -> tuple[np.memmap, np.ndarray, np.ndarray, Path]:
    """Cria em disco a matriz de atributos do SVM e retorna os metadados alinhados."""
    split_dir = Path(split_dir)
    x_files = sorted(split_dir.glob("X_*.npy"))
    manifest_path = split_dir / "manifest.csv"
    if not x_files or not manifest_path.is_file():
        raise FileNotFoundError(f"Shards ou manifesto ausentes em {split_dir}")

    manifest = pd.read_csv(manifest_path)
    valid_total = 0
    for x_file in x_files:
        y_file = split_dir / x_file.name.replace("X_", "y_", 1)
        y = np.load(y_file, mmap_mode="r")
        valid_total += int(np.isin(y, list(old_to_new_labels.keys())).sum())
    if valid_total == 0:
        raise ValueError(f"Nenhuma amostra válida para SVM em {split_name}.")

    feature_count = (4 * n_mfcc) + (2 * N_MELS)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    memmap_path = output_dir / f"svm_features_{split_name}.npy"
    X_memmap = np.lib.format.open_memmap(
        memmap_path,
        mode="w+",
        dtype=np.float32,
        shape=(valid_total, feature_count),
    )
    y_values = np.empty(valid_total, dtype=np.int64)
    filenames = np.empty(valid_total, dtype=object)
    cursor = 0

    for shard_index, x_file in enumerate(x_files):
        y_file = split_dir / x_file.name.replace("X_", "y_", 1)
        X_shard = np.load(x_file, mmap_mode="r")
        y_shard = np.load(y_file, mmap_mode="r").astype(np.int64)
        shard_manifest = manifest.loc[
            manifest["shard_index"].astype(int) == shard_index
        ].sort_values("row_in_shard")
        if len(shard_manifest) != len(y_shard):
            raise ValueError(f"Manifesto desalinhado no shard {x_file.name}.")
        shard_filenames = shard_manifest["filename"].astype(str).to_numpy()

        valid_local = np.flatnonzero(
            np.isin(y_shard, list(old_to_new_labels.keys()))
        )
        for local_index in valid_local:
            X_memmap[cursor] = extract_handcrafted_features(
                X_shard[local_index], n_mfcc=n_mfcc, top_db=top_db
            )
            y_values[cursor] = old_to_new_labels[int(y_shard[local_index])]
            filenames[cursor] = shard_filenames[local_index]
            cursor += 1

    X_memmap.flush()
    if cursor != valid_total:
        raise RuntimeError(f"Contagem de atributos divergente em {split_name}.")
    return X_memmap, y_values, filenames, memmap_path
