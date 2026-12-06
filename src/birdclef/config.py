"""Configurações centralizadas e caminhos do projeto BirdCLEF."""

from __future__ import annotations

import os
from pathlib import Path


# src/birdclef/config.py -> raiz do repositório
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    os.getenv("BIRDCLEF_DATA_DIR", str(PROJECT_ROOT / "data"))
).expanduser()
ARTIFACTS_ROOT = Path(
    os.getenv("BIRDCLEF_ARTIFACTS_DIR", str(PROJECT_ROOT / "artifacts"))
).expanduser()

COMPETITION_NAME = "birdclef-2024"
RAW_DATA_DIR = DATA_ROOT / "raw" / COMPETITION_NAME
AUDIO_DIR = RAW_DATA_DIR / "train_audio"
METADATA_PATH = RAW_DATA_DIR / "train_metadata.csv"
ZIP_PATH = RAW_DATA_DIR / f"{COMPETITION_NAME}.zip"

INTERIM_DATA_DIR = DATA_ROOT / "interim"
SPLIT_DIR = INTERIM_DATA_DIR / "splits"
SVM_FEATURES_DIR = INTERIM_DATA_DIR / "svm_features"

PROCESSED_DATA_DIR = DATA_ROOT / "processed"
FEATURE_CACHE_DIR = PROCESSED_DATA_DIR / "features"

MODELS_DIR = ARTIFACTS_ROOT / "models"
METRICS_DIR = ARTIFACTS_ROOT / "metrics"
ARTIFACT_METADATA_DIR = ARTIFACTS_ROOT / "metadata"

# Reprodutibilidade e preparação dos dados
RANDOM_STATE = 42
MIN_RATING = 3.5
VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15

# Processamento acústico
SAMPLE_RATE = 32_000
CHUNK_SECONDS = 5
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
FMIN = 0
FMAX = SAMPLE_RATE / 2
TOP_DB = 80
SHARD_SIZE = 256
MIN_VALID_CHUNK_SECONDS = 0.0
EXPECTED_FRAMES = 1 + CHUNK_SAMPLES // HOP_LENGTH
N_MFCC = 20

# Modelagem
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
SCHEDULER_PATIENCE = 3
NUM_WORKERS = 0

FEATURE_CONFIG = {
    "feature_cache_version": 2,
    "sample_rate": SAMPLE_RATE,
    "mono": True,
    "chunk_seconds": CHUNK_SECONDS,
    "n_mels": N_MELS,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "fmin": FMIN,
    "fmax": FMAX,
    "top_db": TOP_DB,
    "min_rating": MIN_RATING,
    "min_valid_chunk_seconds": MIN_VALID_CHUNK_SECONDS,
    "shard_size": SHARD_SIZE,
    "normalization": "per_chunk_db_ref_max_to_0_1",
}


def ensure_project_dirs() -> None:
    """Cria os diretórios utilizados pelo pipeline, sem apagar seu conteúdo."""
    directories = (
        RAW_DATA_DIR,
        SPLIT_DIR,
        SVM_FEATURES_DIR,
        FEATURE_CACHE_DIR,
        MODELS_DIR,
        METRICS_DIR,
        ARTIFACT_METADATA_DIR,
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
