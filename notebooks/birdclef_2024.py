# -*- coding: utf-8 -*-
# jupytext: formats: ipynb,py:percent
# %% [markdown]
# BirdCLEF_2024.ipynb
#
# # BirdCLEF 2024 — Classificação de Espécies de Aves por Áudio
#
# Pipeline de classificação multiclasse com:
# - Ingestão seletiva dos áudios.
# - Divisão estratificada por gravação.
# - Mel Spectrograms persistidos em shards float16.
# - Baseline Linear SVM.
# - CompactBirdCNN com PyTorch.
# - Seleção pelo F1 Macro por gravação na validação.
# - Avaliação final no conjunto de teste.
#
# ## Arquitetura de execução
#
# 1. Google Drive: shards, metadados, modelos e métricas persistentes.
# 2. SSD local: ZIP temporário, áudios extraídos e leitura dos shards.
# 3. Shards float16: reduzem armazenamento e tráfego de I/O.
# 4. CNN compacta: reduz o custo computacional da arquitetura anterior.
# 5. Sampler por shard: reduz leituras aleatórias nos arquivos mmap.
#
# ## Dependências
#
# Execute em uma célula separada, caso necessário:
#
# ```python
# %pip install -q kaggle librosa soundfile numpy pandas matplotlib seaborn \
#     scikit-learn tqdm joblib torch
# ```
#
# No Colab, configure o segredo `KAGGLE_API_TOKEN` com o JSON:
# `{"username": "...", "key": "..."}`.
# %%

from __future__ import annotations

import concurrent.futures
import gc
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import time
import zipfile

from collections import OrderedDict
from pathlib import Path
from typing import Any

import joblib
import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import soundfile as sf
import torch
import torch.nn as nn

from IPython.display import Audio, display

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from torch.utils.data import Dataset, DataLoader, Sampler

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

sns.set_theme(style="whitegrid")


# %% [markdown]
# ## 1. Configurações do projeto e armazenamento híbrido
#
# Altere os parâmetros nesta célula.
#
# A configuração utilizada na extração é incluída na assinatura do cache.
# Se um parâmetro de processamento mudar, os shards serão considerados
# incompatíveis e reconstruídos.
#
# O protocolo principal permanece com chunks de 5 segundos.
# Experimentos com 10 ou 15 segundos devem ser executados separadamente.
# %%

try:
    from google.colab import drive as colab_drive
    from google.colab import userdata

    IN_COLAB = True

except ImportError:
    colab_drive = None
    userdata = None
    IN_COLAB = False


if IN_COLAB:
    colab_drive.mount("/content/drive")

    PERSISTENT_ROOT = Path(
        "/content/drive/MyDrive/BirdCLEF_2024_Artifacts"
    )

    LOCAL_WORK_ROOT = Path(
        "/content/birdclef_tmp_work"
    )

else:
    PERSISTENT_ROOT = (
        Path.home() / "BirdCLEF_2024_Artifacts"
    )

    LOCAL_WORK_ROOT = PERSISTENT_ROOT / "tmp_work"


PERSISTENT_ROOT.mkdir(parents=True, exist_ok=True)
LOCAL_WORK_ROOT.mkdir(parents=True, exist_ok=True)


RAW_DATA_DIR = LOCAL_WORK_ROOT / "raw"
AUDIO_DIR = RAW_DATA_DIR / "train_audio"

LOCAL_PREPARED_DIR = LOCAL_WORK_ROOT / "prepared"

PREPARED_DIR = PERSISTENT_ROOT / "prepared"
SPLIT_DIR = PREPARED_DIR / "splits"
MODEL_DIR = PREPARED_DIR / "models"
RESULTS_DIR = PREPARED_DIR / "modeling_results"

SVM_CACHE_LOCAL_DIR = LOCAL_PREPARED_DIR / "svm_features"
SVM_CACHE_PERSISTENT_DIR = PREPARED_DIR / "svm_features"


for directory in [
    RAW_DATA_DIR,
    LOCAL_PREPARED_DIR,
    PREPARED_DIR,
    SPLIT_DIR,
    MODEL_DIR,
    RESULTS_DIR,
    SVM_CACHE_LOCAL_DIR,
    SVM_CACHE_PERSISTENT_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


COMPETITION_NAME = "birdclef-2024"
METADATA_FILENAME = "train_metadata.csv"


RANDOM_STATE = 42

MIN_RATING = 3.5

VALIDATION_SIZE = 0.15
TEST_SIZE = 0.15


# Processamento de áudio
SAMPLE_RATE = 32_000

CHUNK_SECONDS = 5
CHUNK_SAMPLES = SAMPLE_RATE * CHUNK_SECONDS

N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512

FMIN = 0
FMAX = SAMPLE_RATE / 2

TOP_DB = 80

SHARD_SIZE = 1024

MIN_VALID_CHUNK_SECONDS = 1.0


# Cache e persistência
REPROCESS_CHUNKS = False

LOAD_EXISTING_MODELS = True
FORCE_RETRAIN_MODELS = False


# Modelagem
N_MFCC = 20

BATCH_SIZE = 128
EPOCHS = 40

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

EARLY_STOPPING_PATIENCE = 8
SCHEDULER_PATIENCE = 3


# Data augmentation
USE_SPEC_AUGMENT = True

SPEC_AUGMENT_NOISE_STD = 0.0

# MixUp permanece desativado no experimento principal.
# Ative apenas em uma execução experimental separada.
USE_MIXUP = False

MIXUP_ALPHA = 0.2
MIXUP_PROBABILITY = 0.35


# Otimizações PyTorch
USE_CHANNELS_LAST = True
PREFETCH_FACTOR = 2


CPU_COUNT = os.cpu_count() or 2

EXTRACTION_WORKERS = max(1, CPU_COUNT - 1)

NUM_WORKERS = (
    min(2, max(0, CPU_COUNT - 1))
    if IN_COLAB
    else 0
)


DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


if DEVICE.type == "cpu":
    BATCH_SIZE = min(BATCH_SIZE, 64)


PIN_MEMORY = DEVICE.type == "cuda"


if DEVICE.type == "cuda":
    torch.backends.cudnn.benchmark = True


FEATURE_CONFIG = {
    "feature_cache_version": 3,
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
    "dtype": "float16",
    "normalization": "per_chunk_db_ref_max_to_0_1",
}


EXPECTED_FRAMES = 1 + CHUNK_SAMPLES // HOP_LENGTH


print(f"Dispositivo: {DEVICE}")
print(f"CPUs disponíveis: {CPU_COUNT}")
print(f"Workers extração: {EXTRACTION_WORKERS}")
print(f"Workers DataLoader: {NUM_WORKERS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"MixUp: {USE_MIXUP}")
print(f"SpecAugment: {USE_SPEC_AUGMENT}")


if DEVICE.type == "cuda":
    try:
        print(torch.cuda.get_device_name(DEVICE))
    except Exception:
        pass


print(f"Persistência: {PREPARED_DIR.resolve()}")
print(f"Trabalho local: {LOCAL_PREPARED_DIR.resolve()}")

print(
    "Shape de cada Mel Spectrogram: "
    f"({N_MELS}, {EXPECTED_FRAMES}) [float16]"
)


# %% [markdown]
# ## 2. Download seletivo e carregamento dos metadados
#
# - `train_metadata.csv` é salvo permanentemente no Drive.
# - Os áudios são extraídos seletivamente para o SSD local.
# - O ZIP da competição é mantido durante a geração dos três splits.
# - O ZIP só é removido depois que train, validation e test estiverem processados.
# %%

def configure_kaggle_token() -> None:
    """Configura credenciais do Kaggle via Colab Secrets ou ambiente."""

    if (
        os.environ.get("KAGGLE_USERNAME")
        and os.environ.get("KAGGLE_KEY")
    ):
        return

    if IN_COLAB and userdata is not None:

        for secret_name in (
            "KAGGLE_API_TOKEN",
            "KAGGLE_JSON",
            "KAGGLE_KEY",
        ):

            try:
                secret_val = userdata.get(secret_name)

                if secret_val:
                    parsed = json.loads(secret_val)

                    os.environ["KAGGLE_USERNAME"] = parsed["username"]
                    os.environ["KAGGLE_KEY"] = parsed["key"]

                    return

            except Exception:
                continue

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"

    if not kaggle_json.is_file():
        raise RuntimeError(
            "Credenciais do Kaggle não encontradas. "
            "No Colab, adicione o segredo KAGGLE_API_TOKEN "
            "contendo o JSON {'username': '...', 'key': '...'}."
        )


def ensure_metadata_csv() -> Path:
    """Garante que train_metadata.csv exista no armazenamento persistente."""

    persistent_meta = PREPARED_DIR / METADATA_FILENAME

    if persistent_meta.is_file():
        return persistent_meta

    local_meta = RAW_DATA_DIR / METADATA_FILENAME

    if not local_meta.is_file():

        configure_kaggle_token()

        print("Baixando train_metadata.csv do Kaggle...")

        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                COMPETITION_NAME,
                "-f",
                METADATA_FILENAME,
                "-p",
                str(RAW_DATA_DIR),
            ],
            check=True,
        )

        zipped_meta = RAW_DATA_DIR / f"{METADATA_FILENAME}.zip"

        if zipped_meta.is_file():

            with zipfile.ZipFile(zipped_meta) as archive:
                archive.extractall(RAW_DATA_DIR)

            zipped_meta.unlink(missing_ok=True)

    if not local_meta.is_file():
        raise FileNotFoundError(
            f"Falha ao obter {METADATA_FILENAME}."
        )

    tmp_meta = persistent_meta.with_name(
        persistent_meta.name + ".tmp"
    )

    shutil.copy2(local_meta, tmp_meta)

    os.replace(tmp_meta, persistent_meta)

    return persistent_meta


def download_and_extract_filtered_audio(
    required_filenames: list[str],
) -> None:
    """
    Baixa o ZIP no SSD local e extrai apenas os áudios necessários.

    O ZIP não é removido nesta função, pois ela pode ser chamada
    separadamente para train, validation e test.
    """

    missing_members = {
        f"train_audio/{fname}"
        for fname in required_filenames
        if not (AUDIO_DIR / fname).is_file()
    }

    if not missing_members:
        print(
            "Todos os áudios filtrados já estão extraídos "
            "no SSD local."
        )
        return

    zip_path = RAW_DATA_DIR / f"{COMPETITION_NAME}.zip"

    if not zip_path.is_file():

        configure_kaggle_token()

        print(
            "Baixando pacote da competição no SSD local "
            f"({len(missing_members):,} áudios necessários)..."
        )

        subprocess.run(
            [
                "kaggle",
                "competitions",
                "download",
                "-c",
                COMPETITION_NAME,
                "-p",
                str(RAW_DATA_DIR),
            ],
            check=True,
        )

        candidates = list(RAW_DATA_DIR.glob("*.zip"))

        if not candidates:
            raise FileNotFoundError(
                "O ZIP da competição não foi encontrado após o download."
            )

        zip_path = candidates[0]

    print(
        "Extraindo seletivamente os áudios filtrados "
        "para o SSD local..."
    )

    with zipfile.ZipFile(zip_path) as archive:

        archive_members = set(archive.namelist())

        to_extract = sorted(
            missing_members & archive_members
        )

        for member in tqdm(
            to_extract,
            desc="Extraindo áudios filtrados",
        ):
            archive.extract(member, RAW_DATA_DIR)

    print(
        "Extração seletiva concluída; ZIP preservado "
        "para os próximos splits."
    )


metadata_path = ensure_metadata_csv()

train_metadata = pd.read_csv(metadata_path)

print(
    f"Registros brutos em train_metadata.csv: "
    f"{len(train_metadata):,}"
)

print(f"Colunas: {len(train_metadata.columns)}")

display(train_metadata.head())


# %% [markdown]
# ## 3. Exploração inicial dos dados
# %%

print("--- Tipos e valores ausentes ---")

train_metadata.info()

display(
    train_metadata
    .isna()
    .sum()
    .sort_values(ascending=False)
    .to_frame("missing")
)


required_columns = {
    "filename",
    "rating",
    "primary_label",
}

missing_columns = required_columns - set(train_metadata.columns)

if missing_columns:
    raise ValueError(
        f"Colunas obrigatórias ausentes: {sorted(missing_columns)}"
    )


fig, axes = plt.subplots(1, 2, figsize=(16, 6))

(
    train_metadata["primary_label"]
    .value_counts()
    .head(20)
    .sort_values()
    .plot(kind="barh", ax=axes[0])
)

axes[0].set_title("20 espécies com mais gravações")
axes[0].set_xlabel("Gravações")
axes[0].set_ylabel("Espécie")


rating_counts = (
    train_metadata["rating"]
    .fillna("Sem avaliação")
    .astype(str)
    .value_counts()
)

rating_counts.plot(kind="bar", ax=axes[1])

axes[1].set_title("Distribuição do rating")
axes[1].set_xlabel("Rating")
axes[1].set_ylabel("Gravações")

plt.tight_layout()
plt.show()


if {"longitude", "latitude"}.issubset(train_metadata.columns):

    geo = train_metadata.dropna(
        subset=["longitude", "latitude"]
    )

    plt.figure(figsize=(10, 6))

    plt.scatter(
        geo["longitude"],
        geo["latitude"],
        alpha=0.25,
        s=8,
    )

    plt.title("Distribuição geográfica das gravações")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")

    plt.tight_layout()
    plt.show()


# %% [markdown]
# ## 4. Limpeza e filtro por qualidade
#
# Filtra `rating >= MIN_RATING`, remove duplicatas e prepara a lista
# exata de arquivos necessários antes da extração dos áudios.
# %%

clean_metadata = train_metadata.copy()

clean_metadata["rating"] = pd.to_numeric(
    clean_metadata["rating"],
    errors="coerce",
)


initial_count = len(clean_metadata)

clean_metadata = clean_metadata.dropna(
    subset=["filename", "rating", "primary_label"]
).copy()

clean_metadata["filename"] = (
    clean_metadata["filename"]
    .astype(str)
    .str.strip()
)

clean_metadata["primary_label"] = (
    clean_metadata["primary_label"]
    .astype(str)
    .str.strip()
)

clean_metadata = clean_metadata[
    clean_metadata["filename"].ne("")
    & clean_metadata["primary_label"].ne("")
].copy()


before_rating_count = len(clean_metadata)

clean_metadata = clean_metadata[
    clean_metadata["rating"] >= MIN_RATING
].copy()

after_rating_count = len(clean_metadata)


before_dedup_count = len(clean_metadata)

clean_metadata = clean_metadata.drop_duplicates(
    subset="filename",
    keep="first",
).copy()

duplicate_count = before_dedup_count - len(clean_metadata)


clean_metadata["audio_path"] = clean_metadata["filename"].map(
    lambda filename: str(AUDIO_DIR / filename)
)

clean_metadata = clean_metadata.reset_index(drop=True)


if clean_metadata.empty:
    raise ValueError(
        "Nenhuma gravação permaneceu após a limpeza."
    )


print("--- Resumo da limpeza ---")

print(f"Registros originais: {initial_count:,}")
print(
    "Após remoção de metadados ausentes: "
    f"{before_rating_count:,}"
)
print(
    f"Após rating >= {MIN_RATING}: "
    f"{after_rating_count:,}"
)
print(f"Duplicatas removidas: {duplicate_count:,}")
print(f"Registros elegíveis: {len(clean_metadata):,}")
print(
    "Espécies elegíveis: "
    f"{clean_metadata['primary_label'].nunique():,}"
)


pre_rating = (
    train_metadata
    .dropna(subset=["primary_label"])
    .groupby("primary_label")
    .size()
)

post_rating = (
    clean_metadata
    .groupby("primary_label")
    .size()
)


retention = pd.concat(
    [
        pre_rating.rename("before_filter"),
        post_rating.rename("after_filter"),
    ],
    axis=1,
).fillna(0)


retention["retention_pct"] = np.where(
    retention["before_filter"] > 0,
    retention["after_filter"]
    / retention["before_filter"]
    * 100,
    np.nan,
)

retention = retention.sort_values("after_filter")

display(retention.head(20))

retention.to_csv(
    RESULTS_DIR / "species_retention_after_rating.csv"
)


# %% [markdown]
# ## 5. Divisão estratificada por espécie: treino, validação e teste
#
# A divisão ocorre antes da geração dos chunks.
#
# Cada gravação original pertence a apenas um conjunto.
# Espécies com menos de três gravações ficam exclusivamente no treino.
#
# A sobreposição de autores é auditada, mas não bloqueia a divisão.
# %%

def split_metadata_by_species(
    dataframe: pd.DataFrame,
    validation_size: float,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Divide gravações por espécie, mantendo pelo menos uma
    gravação no treino, validação e teste quando possível.
    """

    if (
        validation_size <= 0
        or test_size <= 0
        or validation_size + test_size >= 1
    ):
        raise ValueError(
            "VALIDATION_SIZE e TEST_SIZE devem ser positivos "
            "e somar menos que 1."
        )

    train_parts = []
    validation_parts = []
    test_parts = []

    train_only_classes = []

    for species_index, (species, group) in enumerate(
        dataframe.groupby("primary_label", sort=True)
    ):

        group = group.sample(
            frac=1,
            random_state=random_state + species_index,
        ).reset_index(drop=True)

        n = len(group)

        if n < 3:
            train_parts.append(group)
            train_only_classes.append(str(species))
            continue

        n_test = max(
            1,
            int(round(n * test_size)),
        )

        n_validation = max(
            1,
            int(round(n * validation_size)),
        )

        while n_test + n_validation > n - 1:

            if n_test >= n_validation and n_test > 1:
                n_test -= 1

            elif n_validation > 1:
                n_validation -= 1

            else:
                break

        test_group = group.iloc[:n_test].copy()

        validation_group = group.iloc[
            n_test:n_test + n_validation
        ].copy()

        train_group = group.iloc[
            n_test + n_validation:
        ].copy()

        if (
            train_group.empty
            or validation_group.empty
            or test_group.empty
        ):
            raise RuntimeError(
                f"Split inválido para a espécie {species!r} "
                f"com {n} gravações."
            )

        train_parts.append(train_group)
        validation_parts.append(validation_group)
        test_parts.append(test_group)

    train_split = (
        pd.concat(train_parts, ignore_index=True)
        .sample(frac=1, random_state=random_state + 100)
        .reset_index(drop=True)
    )

    validation_split = (
        pd.concat(validation_parts, ignore_index=True)
        .sample(frac=1, random_state=random_state + 200)
        .reset_index(drop=True)
    )

    test_split = (
        pd.concat(test_parts, ignore_index=True)
        .sample(frac=1, random_state=random_state + 300)
        .reset_index(drop=True)
    )

    return (
        train_split,
        validation_split,
        test_split,
        train_only_classes,
    )


species_list = sorted(
    clean_metadata["primary_label"].unique().tolist()
)

label_to_id = {
    species: index
    for index, species in enumerate(species_list)
}

clean_metadata["label_id"] = (
    clean_metadata["primary_label"]
    .map(label_to_id)
    .astype(int)
)


train_df, val_df, test_df, train_only_classes = (
    split_metadata_by_species(
        clean_metadata,
        validation_size=VALIDATION_SIZE,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
)


train_files = set(train_df["filename"])
validation_files = set(val_df["filename"])
test_files = set(test_df["filename"])


assert train_files.isdisjoint(validation_files)
assert train_files.isdisjoint(test_files)
assert validation_files.isdisjoint(test_files)

assert (
    train_files
    | validation_files
    | test_files
) == set(clean_metadata["filename"])


# Auditoria de sobreposição de autores.
AUTHOR_COLUMN = (
    "author"
    if "author" in clean_metadata.columns
    else None
)

author_overlap_rows = []

if AUTHOR_COLUMN:

    author_sets = {
        "train": set(
            train_df[AUTHOR_COLUMN].dropna().astype(str)
        ),
        "validation": set(
            val_df[AUTHOR_COLUMN].dropna().astype(str)
        ),
        "test": set(
            test_df[AUTHOR_COLUMN].dropna().astype(str)
        ),
    }

    for left, right in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:

        overlap = author_sets[left] & author_sets[right]

        author_overlap_rows.append({
            "split_a": left,
            "split_b": right,
            "overlapping_authors": len(overlap),
        })

    author_overlap_df = pd.DataFrame(author_overlap_rows)

    display(author_overlap_df)

    author_overlap_df.to_csv(
        RESULTS_DIR / "author_overlap_audit.csv",
        index=False,
    )

    if (
        author_overlap_df["overlapping_authors"] > 0
    ).any():

        print(
            "ATENÇÃO: há autores presentes em mais de um split. "
            "Os resultados medem generalização por gravação, "
            "não necessariamente generalização para autores inéditos."
        )


for split_name, split_df in [
    ("train", train_df),
    ("validation", val_df),
    ("test", test_df),
]:

    split_df.to_csv(
        SPLIT_DIR / f"{split_name}_metadata.csv",
        index=False,
    )


with open(
    PREPARED_DIR / "label_to_id.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        label_to_id,
        file,
        ensure_ascii=False,
        indent=2,
    )


split_summary = pd.DataFrame([
    {
        "split": "train",
        "recordings": len(train_df),
        "species": train_df["primary_label"].nunique(),
    },
    {
        "split": "validation",
        "recordings": len(val_df),
        "species": val_df["primary_label"].nunique(),
    },
    {
        "split": "test",
        "recordings": len(test_df),
        "species": test_df["primary_label"].nunique(),
    },
])

print("--- Divisão dos dados ---")

display(split_summary)

print(
    "Classes com menos de 3 gravações "
    f"(somente treino): {len(train_only_classes)}"
)


# %% [markdown]
# ## 6. Funções de processamento de áudio
#
# O protocolo principal permanece em chunks de 5 segundos.
#
# Experimentos com trechos de 10 ou 15 segundos devem ser realizados
# separadamente, pois alteram cache, número de amostras e custo computacional.
# %%

def load_audio_fast(
    path: str | Path,
    target_sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Carrega áudio com soundfile e reamostra somente quando necessário."""

    audio, sr = sf.read(
        path,
        dtype="float32",
        always_2d=False,
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != target_sr:
        audio = librosa.resample(
            audio,
            orig_sr=sr,
            target_sr=target_sr,
        )

    return np.asarray(audio, dtype=np.float32)


def split_audio_into_chunks(audio: np.ndarray):
    """
    Gera:
    (índice, chunk padronizado, amostras válidas, padding).
    """

    if audio.ndim != 1:
        raise ValueError(
            "O áudio deve estar em mono (array unidimensional)."
        )

    if audio.size == 0:
        return

    for chunk_index, start in enumerate(
        range(0, len(audio), CHUNK_SAMPLES)
    ):

        raw_chunk = audio[
            start:start + CHUNK_SAMPLES
        ]

        valid_samples = len(raw_chunk)

        if (
            valid_samples / SAMPLE_RATE
            < MIN_VALID_CHUNK_SECONDS
        ):
            continue

        padding_samples = CHUNK_SAMPLES - valid_samples

        if padding_samples:
            chunk = np.pad(
                raw_chunk,
                (0, padding_samples),
                mode="constant",
            )
        else:
            chunk = raw_chunk

        yield (
            chunk_index,
            chunk.astype(np.float32, copy=False),
            valid_samples,
            padding_samples,
        )


def extract_normalized_mel(
    audio: np.ndarray,
    dtype: np.dtype = np.float16,
) -> np.ndarray:
    """
    Extrai Mel Spectrogram fixo normalizado em [0, 1].
    """

    audio = np.asarray(audio, dtype=np.float32)

    if audio.shape != (CHUNK_SAMPLES,):
        raise ValueError(
            f"Chunk com shape {audio.shape}; "
            f"esperado ({CHUNK_SAMPLES},)."
        )

    if np.max(np.abs(audio)) < 1e-8:
        return np.zeros(
            (N_MELS, EXPECTED_FRAMES),
            dtype=dtype,
        )

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN,
        fmax=FMAX,
        power=2.0,
    )

    mel_db = librosa.power_to_db(
        mel_power,
        ref=np.max,
        top_db=TOP_DB,
    )

    mel_normalized = np.clip(
        (mel_db + TOP_DB) / TOP_DB,
        0.0,
        1.0,
    )

    if mel_normalized.shape[1] < EXPECTED_FRAMES:

        missing_frames = (
            EXPECTED_FRAMES - mel_normalized.shape[1]
        )

        mel_normalized = np.pad(
            mel_normalized,
            ((0, 0), (0, missing_frames)),
            mode="constant",
        )

    elif mel_normalized.shape[1] > EXPECTED_FRAMES:

        mel_normalized = mel_normalized[
            :, :EXPECTED_FRAMES
        ]

    return mel_normalized.astype(dtype)


# %% [markdown]
# ## 7. Cache versionado, extração paralela e retomada transacional
#
# Os shards são:
#
# - Gerados no SSD local.
# - Salvos em `float16`.
# - Replicados atomicamente para o Google Drive.
# - Retomados a partir do último shard confirmado.
#
# Uma gravação com erro impede que o cache seja marcado como completo.
# Os shards já concluídos permanecem disponíveis para a próxima execução.
# %%

def json_default(value: Any):
    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Tipo não serializável: {type(value)}"
    )


def build_cache_signature(dataframe: pd.DataFrame) -> str:
    """Gera assinatura determinística independente do caminho temporário."""

    relevant_columns = [
        "filename",
        "primary_label",
        "label_id",
        "rating",
    ]

    records = []

    ordered = dataframe[
        relevant_columns
    ].sort_values("filename")

    for (
        filename,
        primary_label,
        label_id,
        rating,
    ) in ordered.itertuples(index=False, name=None):

        records.append({
            "filename": str(filename),
            "primary_label": str(primary_label),
            "label_id": int(label_id),
            "rating": float(rating),
        })

    payload = {
        "feature_config": FEATURE_CONFIG,
        "dtype": "float16",
        "records": records,
    }

    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=json_default,
    ).encode("utf-8")

    return hashlib.sha256(canonical).hexdigest()


def atomic_save_npy(
    path: Path,
    array: np.ndarray,
) -> None:
    """Salva NPY usando arquivo temporário."""

    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    with open(temporary_path, "wb") as file:
        np.save(file, array)

    os.replace(temporary_path, path)


def atomic_copy_file(
    src: Path,
    dst: Path,
) -> None:
    """Copia arquivo atomicamente."""

    dst.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    tmp_dst = dst.with_name(
        dst.name + ".tmp"
    )

    shutil.copy2(src, tmp_dst)

    os.replace(tmp_dst, dst)


def sync_split_shards(
    split_name: str,
    direction: str = "drive_to_local",
) -> None:
    """Sincroniza shards e metadados entre Drive e SSD local."""

    if direction == "drive_to_local":

        src_dir = PREPARED_DIR / split_name
        dst_dir = LOCAL_PREPARED_DIR / split_name

    elif direction == "local_to_drive":

        src_dir = LOCAL_PREPARED_DIR / split_name
        dst_dir = PREPARED_DIR / split_name

    else:

        raise ValueError(
            f"Direção de sincronização inválida: {direction}"
        )

    dst_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    if (
        not src_dir.exists()
        or src_dir.resolve() == dst_dir.resolve()
    ):
        return

    for src_file in src_dir.iterdir():

        if (
            not src_file.is_file()
            or src_file.name.endswith(".tmp")
        ):
            continue

        dst_file = dst_dir / src_file.name

        if (
            not dst_file.exists()
            or dst_file.stat().st_size != src_file.stat().st_size
        ):

            atomic_copy_file(
                src_file,
                dst_file,
            )


def validate_feature_cache(
    split_name: str,
    dataframe: pd.DataFrame,
    target_dir: Path | None = None,
) -> int | None:
    """Valida integridade dos shards e retorna total de chunks."""

    base_dir = (
        target_dir
        if target_dir is not None
        else PREPARED_DIR
    )

    split_dir = base_dir / split_name

    metadata_path = split_dir / "cache_metadata.json"
    manifest_path = split_dir / "manifest.csv"

    if (
        not metadata_path.is_file()
        or not manifest_path.is_file()
    ):
        return None

    try:

        with open(
            metadata_path,
            "r",
            encoding="utf-8",
        ) as file:

            cache_metadata = json.load(file)

        expected_signature = build_cache_signature(dataframe)

        if (
            cache_metadata.get("config_signature")
            != expected_signature
        ):

            print(
                f"[{split_name}] Cache incompatível "
                "com configuração/metadados atuais."
            )

            return None

        if cache_metadata.get("processing_errors", 0) != 0:
            return None

        if (
            cache_metadata.get("expected_recordings")
            != len(dataframe)
        ):
            return None

        x_files = sorted(
            split_dir.glob("X_*.npy")
        )

        y_files = sorted(
            split_dir.glob("y_*.npy")
        )

        if (
            not x_files
            or len(x_files) != len(y_files)
        ):
            return None

        total_chunks = 0

        for x_file, y_file in zip(x_files, y_files):

            if (
                x_file.name.replace("X_", "y_", 1)
                != y_file.name
            ):
                return None

            X = np.load(
                x_file,
                mmap_mode="r",
            )

            y = np.load(
                y_file,
                mmap_mode="r",
            )

            if (
                X.ndim != 3
                or X.shape[1:] != (N_MELS, EXPECTED_FRAMES)
            ):
                return None

            if X.dtype != np.float16:
                return None

            if y.ndim != 1 or len(X) != len(y):
                return None

            if not np.issubdtype(y.dtype, np.integer):
                return None

            total_chunks += len(y)

        manifest = pd.read_csv(manifest_path)

        required_manifest_columns = {
            "filename",
            "primary_label",
            "label_id",
            "shard_index",
            "row_in_shard",
            "valid_samples",
            "padding_samples",
        }

        if not required_manifest_columns.issubset(
            manifest.columns
        ):
            return None

        if len(manifest) != total_chunks:
            return None

        if (
            set(manifest["filename"].astype(str))
            != set(dataframe["filename"].astype(str))
        ):
            return None

        if (
            manifest["filename"].nunique()
            != len(dataframe)
        ):
            return None

        if (
            cache_metadata.get("total_chunks")
            != total_chunks
        ):
            return None

        return total_chunks

    except Exception as error:

        print(
            f"[{split_name}] Falha na validação do cache: {error}"
        )

        return None


def _extract_recording_worker(
    task: dict[str, Any],
) -> dict[str, Any]:
    """Worker para decodificar áudio e extrair Mel Spectrograms."""

    filename = str(task["filename"])

    try:

        audio = load_audio_fast(
            task["audio_path"],
            target_sr=SAMPLE_RATE,
        )

        if audio.size == 0:
            raise ValueError("Arquivo de áudio vazio.")

        mels = []
        meta_rows = []

        for (
            chunk_index,
            chunk,
            valid_samples,
            padding_samples,
        ) in split_audio_into_chunks(audio):

            mel_norm = extract_normalized_mel(
                chunk,
                dtype=np.float16,
            )

            mels.append(mel_norm)

            meta_rows.append({
                "filename": filename,
                "primary_label": str(task["primary_label"]),
                "label_id": int(task["label_id"]),
                "rating": float(task["rating"]),
                "author": str(task.get("author", "")),
                "chunk_index": int(chunk_index),
                "valid_samples": int(valid_samples),
                "valid_seconds": float(
                    valid_samples / SAMPLE_RATE
                ),
                "padding_samples": int(padding_samples),
                "padding_ratio": float(
                    padding_samples / CHUNK_SAMPLES
                ),
            })

        if not mels:
            raise ValueError(
                "A gravação não gerou chunks válidos."
            )

        return {
            "ok": True,
            "filename": filename,
            "mels": mels,
            "meta": meta_rows,
        }

    except Exception as error:

        return {
            "ok": False,
            "filename": filename,
            "error": repr(error),
        }


def save_features_for_split(
    dataframe: pd.DataFrame,
    split_name: str,
    force: bool = False,
) -> int:
    """
    Extrai Mel Spectrograms em float16 usando múltiplos processos
    e retomada por shard.
    """

    if split_name not in {
        "train",
        "validation",
        "test",
    }:
        raise ValueError(
            f"Split inválido: {split_name}"
        )

    local_split_dir = LOCAL_PREPARED_DIR / split_name
    drive_split_dir = PREPARED_DIR / split_name

    local_split_dir.mkdir(parents=True, exist_ok=True)
    drive_split_dir.mkdir(parents=True, exist_ok=True)

    signature = build_cache_signature(dataframe)

    resume_metadata_path = (
        local_split_dir / "resume_metadata.json"
    )

    def remove_cache_files(target_dir: Path) -> None:

        patterns = [
            "X_*.npy",
            "y_*.npy",
            "manifest_shard_*.csv",
            "shard_*.complete",
            "manifest.csv",
            "cache_metadata.json",
            "processing_errors.csv",
            "resume_metadata.json",
            "*.tmp",
        ]

        for pattern in patterns:

            for path in target_dir.glob(pattern):

                if path.is_file():
                    path.unlink(missing_ok=True)

    if force:

        print(
            f"[{split_name}] REPROCESS_CHUNKS=True: "
            "limpando shards locais e no Drive."
        )

        remove_cache_files(local_split_dir)
        remove_cache_files(drive_split_dir)

    else:

        sync_split_shards(
            split_name,
            direction="drive_to_local",
        )

        if resume_metadata_path.exists():

            with open(
                resume_metadata_path,
                "r",
                encoding="utf-8",
            ) as file:

                old_resume = json.load(file)

            if (
                old_resume.get("config_signature")
                != signature
            ):

                print(
                    f"[{split_name}] Assinatura mudou; "
                    "descartando shards incompatíveis."
                )

                remove_cache_files(local_split_dir)
                remove_cache_files(drive_split_dir)

    resume_metadata = {
        "split": split_name,
        "config_signature": signature,
        "feature_config": FEATURE_CONFIG,
        "dtype": "float16",
        "updated_at_utc": pd.Timestamp.utcnow().isoformat(),
    }

    resume_tmp = resume_metadata_path.with_name(
        resume_metadata_path.name + ".tmp"
    )

    with open(
        resume_tmp,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            resume_metadata,
            file,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )

    os.replace(
        resume_tmp,
        resume_metadata_path,
    )

    atomic_copy_file(
        resume_metadata_path,
        drive_split_dir / "resume_metadata.json",
    )

    for temporary_path in local_split_dir.glob("*.tmp"):
        temporary_path.unlink(missing_ok=True)

    expected_files = set(
        dataframe["filename"].astype(str)
    )

    completed_recordings = set()

    total_chunks = 0
    next_shard_index = 0

    while True:

        shard_index = next_shard_index

        x_path = local_split_dir / f"X_{shard_index:05d}.npy"
        y_path = local_split_dir / f"y_{shard_index:05d}.npy"

        manifest_part_path = (
            local_split_dir
            / f"manifest_shard_{shard_index:05d}.csv"
        )

        marker_path = (
            local_split_dir
            / f"shard_{shard_index:05d}.complete"
        )

        if not marker_path.exists():
            break

        try:

            if not (
                x_path.is_file()
                and y_path.is_file()
                and manifest_part_path.is_file()
            ):
                raise ValueError(
                    "Arquivos do shard incompletos."
                )

            X_check = np.load(
                x_path,
                mmap_mode="r",
            )

            y_check = np.load(
                y_path,
                mmap_mode="r",
            )

            manifest_part = pd.read_csv(
                manifest_part_path
            )

            if (
                X_check.ndim != 3
                or X_check.shape[1:] != (N_MELS, EXPECTED_FRAMES)
                or X_check.dtype != np.float16
            ):

                raise ValueError(
                    f"Shape/dtype inválido em X: "
                    f"{X_check.shape} ({X_check.dtype})"
                )

            if (
                y_check.ndim != 1
                or len(X_check) != len(y_check)
            ):
                raise ValueError(
                    "Dimensões de X e y divergentes."
                )

            if len(manifest_part) != len(y_check):
                raise ValueError(
                    "Manifesto e shard possuem quantidades diferentes."
                )

            shard_recordings = set(
                manifest_part["filename"].astype(str)
            )

            if not shard_recordings.issubset(expected_files):
                raise ValueError(
                    "Shard contém gravações fora do split atual."
                )

            if completed_recordings.intersection(
                shard_recordings
            ):
                raise ValueError(
                    "Gravação duplicada entre shards."
                )

            completed_recordings.update(
                shard_recordings
            )

            total_chunks += len(y_check)
            next_shard_index += 1

        except Exception as error:

            print(
                f"[{split_name}] Shard {shard_index:05d} "
                f"inválido ({error}); reconstruindo a partir dele."
            )

            break

    for target_dir in (
        local_split_dir,
        drive_split_dir,
    ):

        for pattern in (
            "X_*.npy",
            "y_*.npy",
            "manifest_shard_*.csv",
            "shard_*.complete",
        ):

            for path in target_dir.glob(pattern):

                match = re.search(
                    r"(\d{5})",
                    path.name,
                )

                if (
                    match
                    and int(match.group(1)) >= next_shard_index
                ):

                    path.unlink(missing_ok=True)

    pending_df = dataframe.loc[
        ~dataframe["filename"]
        .astype(str)
        .isin(completed_recordings)
    ].copy()

    if completed_recordings:

        print(
            f"[{split_name}] Retomando: "
            f"{len(completed_recordings):,}/{len(expected_files):,} "
            f"gravações confirmadas "
            f"({total_chunks:,} chunks em "
            f"{next_shard_index} shards)."
        )

    if not pending_df.empty:

        download_and_extract_filtered_audio(
            pending_df["filename"].astype(str).tolist()
        )

    feature_buffer = []
    label_buffer = []
    metadata_buffer = []

    errors = []

    shard_index = next_shard_index

    def flush_shard() -> None:

        nonlocal shard_index, total_chunks

        if not feature_buffer:
            return

        X_shard = np.stack(
            feature_buffer
        ).astype(np.float16, copy=False)

        y_shard = np.asarray(
            label_buffer,
            dtype=np.int32,
        )

        x_path = local_split_dir / f"X_{shard_index:05d}.npy"
        y_path = local_split_dir / f"y_{shard_index:05d}.npy"

        manifest_part_path = (
            local_split_dir
            / f"manifest_shard_{shard_index:05d}.csv"
        )

        marker_path = (
            local_split_dir
            / f"shard_{shard_index:05d}.complete"
        )

        atomic_save_npy(
            x_path,
            X_shard,
        )

        atomic_save_npy(
            y_path,
            y_shard,
        )

        manifest_part = pd.DataFrame(
            metadata_buffer
        )

        manifest_tmp = manifest_part_path.with_name(
            manifest_part_path.name + ".tmp"
        )

        manifest_part.to_csv(
            manifest_tmp,
            index=False,
        )

        os.replace(
            manifest_tmp,
            manifest_part_path,
        )

        marker_tmp = marker_path.with_name(
            marker_path.name + ".tmp"
        )

        with open(
            marker_tmp,
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                {
                    "shard_index": shard_index,
                    "chunks": len(y_shard),
                    "recordings": int(
                        manifest_part["filename"].nunique()
                    ),
                    "dtype": "float16",
                    "created_at_utc": pd.Timestamp.utcnow().isoformat(),
                },
                file,
                ensure_ascii=False,
                indent=2,
            )

        os.replace(
            marker_tmp,
            marker_path,
        )

        if (
            drive_split_dir.resolve()
            != local_split_dir.resolve()
        ):

            atomic_copy_file(
                x_path,
                drive_split_dir / x_path.name,
            )

            atomic_copy_file(
                y_path,
                drive_split_dir / y_path.name,
            )

            atomic_copy_file(
                manifest_part_path,
                drive_split_dir / manifest_part_path.name,
            )

            atomic_copy_file(
                marker_path,
                drive_split_dir / marker_path.name,
            )

        total_chunks += len(y_shard)

        size_mb = X_shard.nbytes / (1024 ** 2)

        print(
            f"[{split_name}] shard {shard_index:05d} salvo "
            f"(Drive + Local): {X_shard.shape} "
            f"({size_mb:.1f} MB) | "
            f"{manifest_part['filename'].nunique()} gravações"
        )

        feature_buffer.clear()
        label_buffer.clear()
        metadata_buffer.clear()

        shard_index += 1

    tasks = [
        {
            "filename": str(row.filename),
            "primary_label": str(row.primary_label),
            "label_id": int(row.label_id),
            "rating": float(row.rating),
            "author": (
                str(getattr(row, "author", ""))
                if pd.notna(
                    getattr(row, "author", np.nan)
                )
                else ""
            ),
            "audio_path": str(row.audio_path),
        }
        for row in pending_df.itertuples(index=False)
    ]

    batch_chunk_size = max(
        16,
        EXTRACTION_WORKERS * 8,
    )

    if tasks:

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=EXTRACTION_WORKERS
        ) as executor:

            with tqdm(
                total=len(tasks),
                desc=(
                    f"Extraindo {split_name} "
                    f"({EXTRACTION_WORKERS} workers)"
                ),
            ) as pbar:

                for start_idx in range(
                    0,
                    len(tasks),
                    batch_chunk_size,
                ):

                    batch_tasks = tasks[
                        start_idx:start_idx + batch_chunk_size
                    ]

                    futures = [
                        executor.submit(
                            _extract_recording_worker,
                            task,
                        )
                        for task in batch_tasks
                    ]

                    for future in concurrent.futures.as_completed(
                        futures
                    ):

                        res = future.result()

                        pbar.update(1)

                        if not res["ok"]:

                            errors.append({
                                "filename": res["filename"],
                                "error": res["error"],
                            })

                            continue

                        for mel, meta in zip(
                            res["mels"],
                            res["meta"],
                        ):

                            row_in_shard = len(
                                feature_buffer
                            )

                            feature_buffer.append(mel)

                            label_buffer.append(
                                meta["label_id"]
                            )

                            meta_copy = dict(meta)

                            meta_copy["shard_index"] = int(
                                shard_index
                            )

                            meta_copy["row_in_shard"] = int(
                                row_in_shard
                            )

                            metadata_buffer.append(
                                meta_copy
                            )

                        if len(feature_buffer) >= SHARD_SIZE:
                            flush_shard()

    flush_shard()

    if errors:

        errors_path = (
            local_split_dir / "processing_errors.csv"
        )

        pd.DataFrame(errors).to_csv(
            errors_path,
            index=False,
        )

        atomic_copy_file(
            errors_path,
            drive_split_dir / "processing_errors.csv",
        )

        raise RuntimeError(
            f"Processamento abortado em {split_name}: "
            f"{len(errors)} gravações falharam. "
            "Os shards já concluídos foram preservados para retomada. "
            "Corrija os arquivos indicados em processing_errors.csv "
            "e execute novamente."
        )

    manifest_parts = sorted(
        local_split_dir.glob("manifest_shard_*.csv")
    )

    if not manifest_parts:
        raise RuntimeError(
            f"Nenhum shard foi gerado para {split_name}."
        )

    manifest = pd.concat(
        [
            pd.read_csv(path)
            for path in manifest_parts
        ],
        ignore_index=True,
    )

    failed_files = {
        item["filename"]
        for item in errors
    }

    valid_expected_files = (
        expected_files - failed_files
    )

    if (
        manifest["filename"].nunique()
        != len(valid_expected_files)
    ):

        missing = (
            valid_expected_files
            - set(manifest["filename"].astype(str))
        )

        raise RuntimeError(
            f"Manifesto incompleto em {split_name}: "
            f"{len(missing)} gravações ausentes."
        )

    manifest_path = (
        local_split_dir / "manifest.csv"
    )

    manifest_tmp = manifest_path.with_name(
        manifest_path.name + ".tmp"
    )

    manifest.to_csv(
        manifest_tmp,
        index=False,
    )

    os.replace(
        manifest_tmp,
        manifest_path,
    )

    atomic_copy_file(
        manifest_path,
        drive_split_dir / "manifest.csv",
    )

    (
        local_split_dir / "processing_errors.csv"
    ).unlink(missing_ok=True)

    (
        drive_split_dir / "processing_errors.csv"
    ).unlink(missing_ok=True)

    cache_metadata = {
        "split": split_name,
        "config_signature": signature,
        "feature_config": FEATURE_CONFIG,
        "dtype": "float16",
        "expected_recordings": int(len(dataframe)),
        "processed_recordings": int(
            manifest["filename"].nunique()
        ),
        "total_chunks": int(len(manifest)),
        "shards": int(len(manifest_parts)),
        "processing_errors": len(errors),
        "feature_shape_per_chunk": [
            N_MELS,
            EXPECTED_FRAMES,
        ],
        "created_at_utc": pd.Timestamp.utcnow().isoformat(),
        "resumable": True,
    }

    cache_metadata_path = (
        local_split_dir / "cache_metadata.json"
    )

    cache_tmp = cache_metadata_path.with_name(
        cache_metadata_path.name + ".tmp"
    )

    with open(
        cache_tmp,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            cache_metadata,
            file,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )

    os.replace(
        cache_tmp,
        cache_metadata_path,
    )

    atomic_copy_file(
        cache_metadata_path,
        drive_split_dir / "cache_metadata.json",
    )

    print(
        f"[{split_name}] cache concluído: "
        f"{len(expected_files):,} gravações, "
        f"{len(manifest):,} chunks, "
        f"{len(manifest_parts)} shards float16."
    )

    return int(len(manifest))


def process_or_reuse_chunks(
    dataframe: pd.DataFrame,
    split_name: str,
) -> int:
    """Valida cache local/Drive e sincroniza para o SSD."""

    if not REPROCESS_CHUNKS:

        local_chunks = validate_feature_cache(
            split_name,
            dataframe,
            target_dir=LOCAL_PREPARED_DIR,
        )

        if local_chunks is not None:

            print(
                f"[{split_name}] reutilizando cache válido "
                f"no SSD local: {local_chunks:,} chunks."
            )

            return local_chunks

        drive_chunks = validate_feature_cache(
            split_name,
            dataframe,
            target_dir=PREPARED_DIR,
        )

        if drive_chunks is not None:

            print(
                f"[{split_name}] cache válido encontrado "
                f"no Drive ({drive_chunks:,} chunks). "
                "Sincronizando para SSD local..."
            )

            sync_split_shards(
                split_name,
                direction="drive_to_local",
            )

            return drive_chunks

    print(
        f"[{split_name}] iniciando/retomando extração paralela."
    )

    return save_features_for_split(
        dataframe,
        split_name,
        force=REPROCESS_CHUNKS,
    )


# %% [markdown]
# ### 7.1 Extração/reutilização dos três conjuntos e limpeza dos áudios
#
# O ZIP e os arquivos brutos só são removidos depois que os três splits
# estiverem processados.
# %%

train_chunks = process_or_reuse_chunks(
    train_df,
    "train",
)

validation_chunks = process_or_reuse_chunks(
    val_df,
    "validation",
)

test_chunks = process_or_reuse_chunks(
    test_df,
    "test",
)


if RAW_DATA_DIR.exists():

    shutil.rmtree(
        RAW_DATA_DIR,
        ignore_errors=True,
    )

    print(
        "Diretório temporário de áudios brutos removido "
        "para liberar disco na VM."
    )


print("--- Resumo dos chunks ---")

print(f"Treino: {train_chunks:,}")
print(f"Validação: {validation_chunks:,}")
print(f"Teste: {test_chunks:,}")

print(
    f"Reprocessamento forçado: {REPROCESS_CHUNKS}"
)


# %% [markdown]
# ### 7.2 Diagnóstico de padding e duração efetiva
# %%

padding_summaries = []

for split_name in [
    "train",
    "validation",
    "test",
]:

    manifest_path = (
        LOCAL_PREPARED_DIR
        / split_name
        / "manifest.csv"
    )

    manifest = pd.read_csv(manifest_path)

    padding_summaries.append({
        "split": split_name,
        "chunks": len(manifest),
        "mean_padding_ratio": manifest["padding_ratio"].mean(),
        "p95_padding_ratio": manifest["padding_ratio"].quantile(0.95),
        "chunks_with_padding": int(
            (manifest["padding_samples"] > 0).sum()
        ),
        "recordings": manifest["filename"].nunique(),
    })


padding_summary_df = pd.DataFrame(
    padding_summaries
)

display(padding_summary_df)

padding_summary_df.to_csv(
    RESULTS_DIR / "padding_summary.csv",
    index=False,
)


# %% [markdown]
# ## 8. Distribuição de gravações e chunks por classe
#
# Os pesos de classe utilizam a frequência de chunks no conjunto de treino.
# A suavização pela raiz quadrada reduz pesos extremos em classes raras.
# %%

def count_labels_in_split(
    split_dir: Path,
    num_classes: int,
) -> np.ndarray:
    """Conta rótulos diretamente nos shards."""

    label_files = sorted(
        Path(split_dir).glob("y_*.npy")
    )

    if not label_files:
        raise FileNotFoundError(
            f"Nenhum shard y_*.npy em {split_dir}"
        )

    counts = np.zeros(
        num_classes,
        dtype=np.int64,
    )

    for label_file in label_files:

        labels = np.load(
            label_file,
            mmap_mode="r",
        ).astype(np.int64)

        counts += np.bincount(
            labels,
            minlength=num_classes,
        )[:num_classes]

    return counts


NUM_ORIGINAL_CLASSES = len(label_to_id)

train_chunk_counts = count_labels_in_split(
    LOCAL_PREPARED_DIR / "train",
    NUM_ORIGINAL_CLASSES,
)

active_old_ids = np.flatnonzero(
    train_chunk_counts > 0
).tolist()

if len(active_old_ids) < 2:
    raise ValueError(
        "São necessárias pelo menos duas classes com chunks no treino."
    )


old_to_new = {
    old_id: new_id
    for new_id, old_id in enumerate(active_old_ids)
}

active_species = [
    next(
        name
        for name, idx in label_to_id.items()
        if idx == old_id
    )
    for old_id in active_old_ids
]

new_to_species = {
    idx: name
    for idx, name in enumerate(active_species)
}

NUM_CLASSES = len(active_species)


raw_inv_freq = (
    train_chunk_counts[active_old_ids].sum()
    / (
        NUM_CLASSES
        * np.maximum(
            train_chunk_counts[active_old_ids],
            1,
        )
    )
)

class_weights_np = np.sqrt(raw_inv_freq)

class_weights_np = (
    class_weights_np / class_weights_np.mean()
)

class_weights_tensor = torch.tensor(
    class_weights_np,
    dtype=torch.float32,
    device=DEVICE,
)


train_recording_counts = (
    train_df.groupby("label_id")["filename"]
    .nunique()
    .reindex(active_old_ids, fill_value=0)
    .to_numpy(dtype=np.int64)
)


class_distribution = pd.DataFrame({
    "species": active_species,
    "original_label_id": active_old_ids,
    "train_recordings": train_recording_counts,
    "train_chunks": train_chunk_counts[active_old_ids],
    "class_weight_smoothed": class_weights_np,
})

class_distribution["chunks_per_recording"] = (
    class_distribution["train_chunks"]
    / class_distribution["train_recordings"].replace(0, np.nan)
)

class_distribution = class_distribution.sort_values(
    "train_chunks"
)

display(class_distribution.head(25))

class_distribution.to_csv(
    RESULTS_DIR / "class_distribution_and_weights.csv",
    index=False,
)


# %% [markdown]
# ## 9. Dataset PyTorch baseado em shards float16
#
# - Lê os shards do SSD local.
# - Mantém um cache LRU pequeno de descritores mmap.
# - Converte float16 para float32 sob demanda.
# - Expõe índices por shard para o sampler reduzir leituras aleatórias.
# %%

class NpyShardDataset(Dataset):
    """Dataset float16 em shards, com índices agrupados por shard."""

    def __init__(
        self,
        split_dir: Path,
        old_to_new_labels: dict[int, int],
        max_cached_shards: int = 4,
    ):

        self.split_dir = Path(split_dir)
        self.max_cached_shards = max_cached_shards

        self.x_files = sorted(
            self.split_dir.glob("X_*.npy")
        )

        manifest_path = (
            self.split_dir / "manifest.csv"
        )

        if not self.x_files:
            raise FileNotFoundError(
                f"Nenhum shard encontrado em {self.split_dir}"
            )

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Manifesto ausente: {manifest_path}"
            )

        manifest = pd.read_csv(manifest_path)

        self.cumulative_sizes = []

        self.valid_global_indices = []

        mapped_labels = []
        recording_names = []

        self.indices_by_shard = []

        offset = 0
        dataset_offset = 0

        for shard_index, x_file in enumerate(self.x_files):

            y_file = self.split_dir / x_file.name.replace(
                "X_",
                "y_",
                1,
            )

            if not y_file.is_file():
                raise FileNotFoundError(
                    f"Label shard ausente: {y_file}"
                )

            X_mmap = np.load(
                x_file,
                mmap_mode="r",
            )

            y = np.load(
                y_file,
                mmap_mode="r",
            ).astype(np.int64)

            if (
                X_mmap.ndim != 3
                or X_mmap.shape[1:] != (N_MELS, EXPECTED_FRAMES)
            ):
                raise ValueError(
                    f"Shape inválido em {x_file.name}: {X_mmap.shape}"
                )

            if len(X_mmap) != len(y):
                raise ValueError(
                    f"Quantidade X/y divergente em {x_file.name}"
                )

            shard_manifest = manifest.loc[
                manifest["shard_index"] == shard_index
            ].sort_values("row_in_shard")

            if len(shard_manifest) != len(y):
                raise ValueError(
                    f"Manifesto desalinhado para {x_file.name}"
                )

            valid_mask = np.isin(
                y,
                list(old_to_new_labels.keys()),
            )

            valid_local = np.flatnonzero(valid_mask)

            shard_filenames = (
                shard_manifest["filename"]
                .astype(str)
                .to_numpy()
            )

            for local_index in valid_local:

                old_label = int(y[local_index])

                self.valid_global_indices.append(
                    offset + int(local_index)
                )

                mapped_labels.append(
                    old_to_new_labels[old_label]
                )

                recording_names.append(
                    shard_filenames[local_index]
                )

            self.indices_by_shard.append(
                np.arange(
                    dataset_offset,
                    dataset_offset + len(valid_local),
                    dtype=np.int64,
                )
            )

            dataset_offset += len(valid_local)

            offset += len(y)

            self.cumulative_sizes.append(offset)

        if not self.valid_global_indices:
            raise ValueError(
                f"Nenhuma amostra válida em {self.split_dir}"
            )

        self.valid_global_indices = np.asarray(
            self.valid_global_indices,
            dtype=np.int64,
        )

        self.labels = np.asarray(
            mapped_labels,
            dtype=np.int64,
        )

        self.recording_names = np.asarray(
            recording_names,
            dtype=object,
        )

        self.shard_indices = np.searchsorted(
            self.cumulative_sizes,
            self.valid_global_indices,
            side="right",
        ).astype(np.int32)

        shard_starts = np.where(
            self.shard_indices == 0,
            0,
            np.asarray(self.cumulative_sizes)[
                np.maximum(self.shard_indices - 1, 0)
            ],
        )

        self.local_indices = (
            self.valid_global_indices - shard_starts
        ).astype(np.int32)

        self._shard_cache = OrderedDict()

    def _get_shard_mmap(
        self,
        shard_index: int,
    ) -> np.ndarray:

        if shard_index in self._shard_cache:

            self._shard_cache.move_to_end(
                shard_index
            )

            return self._shard_cache[shard_index]

        mmap_arr = np.load(
            self.x_files[shard_index],
            mmap_mode="r",
        )

        self._shard_cache[shard_index] = mmap_arr

        if len(self._shard_cache) > self.max_cached_shards:

            self._shard_cache.popitem(
                last=False
            )

        return mmap_arr

    def __len__(self) -> int:
        return len(self.valid_global_indices)

    def __getitem__(
        self,
        index: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        shard_index = int(
            self.shard_indices[index]
        )

        local_index = int(
            self.local_indices[index]
        )

        mel = np.array(
            self._get_shard_mmap(shard_index)[local_index],
            dtype=np.float32,
            copy=True,
        )

        return (
            torch.from_numpy(mel).unsqueeze(0),
            torch.tensor(
                int(self.labels[index]),
                dtype=torch.long,
            ),
        )


class ShardBatchSampler(Sampler[list[int]]):
    """
    Forma batches dentro de cada shard.

    A ordem dos shards e a ordem das amostras dentro de cada shard
    são embaralhadas a cada época.
    """

    def __init__(
        self,
        dataset: NpyShardDataset,
        batch_size: int,
        shuffle: bool,
        generator: torch.Generator | None = None,
    ):

        self.groups = [
            indices
            for indices in dataset.indices_by_shard
            if len(indices)
        ]

        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.generator = generator

    def __iter__(self):

        if self.shuffle:

            shard_order = torch.randperm(
                len(self.groups),
                generator=self.generator,
            ).tolist()

        else:

            shard_order = list(
                range(len(self.groups))
            )

        for shard_index in shard_order:

            indices = torch.as_tensor(
                self.groups[shard_index],
                dtype=torch.long,
            )

            if self.shuffle:

                indices = indices[
                    torch.randperm(
                        len(indices),
                        generator=self.generator,
                    )
                ]

            for start in range(
                0,
                len(indices),
                self.batch_size,
            ):

                yield indices[
                    start:start + self.batch_size
                ].tolist()

    def __len__(self) -> int:

        return sum(
            (
                len(group) + self.batch_size - 1
            ) // self.batch_size
            for group in self.groups
        )


train_dataset = NpyShardDataset(
    LOCAL_PREPARED_DIR / "train",
    old_to_new,
)

validation_dataset = NpyShardDataset(
    LOCAL_PREPARED_DIR / "validation",
    old_to_new,
)


print(f"Chunks treino: {len(train_dataset):,}")
print(f"Chunks validação: {len(validation_dataset):,}")
print(f"Classes treinadas: {NUM_CLASSES}")


# %% [markdown]
# ### 9.1 DataLoaders
#
# O sampler embaralha a ordem dos shards e as amostras dentro deles.
# Isso evita o embaralhamento global, que pode causar leituras aleatórias
# nos arquivos mmap.
# %%

generator = torch.Generator()

generator.manual_seed(RANDOM_STATE)


loader_kwargs = {
    "num_workers": NUM_WORKERS,
    "pin_memory": PIN_MEMORY,
    "persistent_workers": NUM_WORKERS > 0,
}

if NUM_WORKERS > 0:
    loader_kwargs["prefetch_factor"] = PREFETCH_FACTOR


train_batch_sampler = ShardBatchSampler(
    train_dataset,
    BATCH_SIZE,
    shuffle=True,
    generator=generator,
)

train_loader = DataLoader(
    train_dataset,
    batch_sampler=train_batch_sampler,
    generator=generator,
    **loader_kwargs,
)

validation_loader = DataLoader(
    validation_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    **loader_kwargs,
)


# %% [markdown]
# ## 10. Data Augmentation — SpecAugment e MixUp opcional
#
# SpecAugment utiliza mascaramento temporal e frequencial.
#
# O ruído aditivo fica desativado por padrão.
# MixUp é controlado separadamente por `USE_MIXUP`.
# %%

def specaugment_batch(
    batch: torch.Tensor,
    max_freq_masks: int = 2,
    max_time_masks: int = 2,
    max_freq_width: int = 12,
    max_time_width: int = 35,
    noise_std: float = SPEC_AUGMENT_NOISE_STD,
) -> torch.Tensor:
    """
    Aplica mascaramento temporal/frequencial e ruído opcional.

    Entrada: [B, 1, F, T]
    """

    augmented = batch.clone()

    batch_size, _, n_mels, n_frames = augmented.shape

    freq_positions = torch.arange(
        n_mels,
        device=augmented.device,
    ).view(1, 1, n_mels, 1)

    time_positions = torch.arange(
        n_frames,
        device=augmented.device,
    ).view(1, 1, 1, n_frames)

    for _ in range(max_freq_masks):

        widths = torch.randint(
            0,
            min(max_freq_width, n_mels) + 1,
            (batch_size,),
            device=augmented.device,
        )

        starts = (
            torch.rand(
                batch_size,
                device=augmented.device,
            )
            * (n_mels - widths + 1)
        ).long()

        keep = (
            freq_positions
            < starts.view(-1, 1, 1, 1)
        ) | (
            freq_positions
            >= (starts + widths).view(-1, 1, 1, 1)
        )

        augmented = augmented * keep

    for _ in range(max_time_masks):

        widths = torch.randint(
            0,
            min(max_time_width, n_frames) + 1,
            (batch_size,),
            device=augmented.device,
        )

        starts = (
            torch.rand(
                batch_size,
                device=augmented.device,
            )
            * (n_frames - widths + 1)
        ).long()

        keep = (
            time_positions
            < starts.view(-1, 1, 1, 1)
        ) | (
            time_positions
            >= (starts + widths).view(-1, 1, 1, 1)
        )

        augmented = augmented * keep

    if noise_std > 0:

        augmented = (
            augmented
            + torch.randn_like(augmented) * noise_std
        )

    return torch.clamp(
        augmented,
        0.0,
        1.0,
    )


original_sample, _ = next(
    iter(
        DataLoader(
            train_dataset,
            batch_size=1,
            shuffle=False,
        )
    )
)

augmented_sample = (
    specaugment_batch(
        original_sample.to(DEVICE)
    )
    .cpu()
    .squeeze()
    .numpy()
)

original_sample_np = (
    original_sample.squeeze().numpy()
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 4),
)

for ax, image, title in [
    (axes[0], original_sample_np, "Original"),
    (axes[1], augmented_sample, "SpecAugment"),
]:

    ax.imshow(
        image,
        origin="lower",
        aspect="auto",
        cmap="magma",
        vmin=0,
        vmax=1,
    )

    ax.set_title(title)
    ax.set_xlabel("Frames")
    ax.set_ylabel("Bandas Mel")

plt.tight_layout()
plt.show()


# %% [markdown]
# ## 11. Métricas e avaliação por chunk e por gravação
#
# A agregação por gravação foi vetorizada.
#
# A implementação anterior percorria cada arquivo e procurava seus índices
# individualmente. A versão abaixo utiliza `factorize`, `bincount` e
# `np.add.at`, evitando a busca repetida O(N × R).
# %%

def calculate_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float | int]:

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=np.int64,
    )

    if len(y_true) == 0:
        raise ValueError(
            "Não é possível avaliar um conjunto vazio."
        )

    labels_union = np.union1d(
        y_true,
        y_pred,
    )

    labels_supported = np.unique(
        y_true
    )

    (
        precision_macro,
        recall_macro,
        f1_macro,
        _,
    ) = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels_union,
        average="macro",
        zero_division=0,
    )

    _, _, f1_macro_supported, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels_supported,
            average="macro",
            zero_division=0,
        )
    )

    _, _, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels_union,
            average="weighted",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Agrega scores por gravação em O(N * C).

    Valida se todos os chunks de uma gravação possuem o mesmo rótulo.
    """

    y_true = np.asarray(
        y_true,
        dtype=np.int64,
    )

    scores = np.asarray(
        scores,
        dtype=np.float32,
    )

    recording_names = np.asarray(
        recording_names,
        dtype=object,
    )

    if (
        len(y_true) != len(scores)
        or len(y_true) != len(recording_names)
    ):
        raise ValueError(
            "y_true, scores e recording_names possuem tamanhos diferentes."
        )

    if scores.ndim != 2:
        raise ValueError(
            "Scores devem ter shape "
            f"(amostras, classes); recebido {scores.shape}"
        )

    if pd.isna(recording_names).any():
        raise ValueError(
            "Há nomes de gravação ausentes na agregação."
        )

    inverse, unique_recordings = pd.factorize(
        recording_names,
        sort=False,
    )

    n_recordings = len(unique_recordings)

    if n_recordings == 0:
        raise ValueError(
            "Nenhuma gravação disponível para agregação."
        )

    label_min = np.full(
        n_recordings,
        np.iinfo(np.int64).max,
        dtype=np.int64,
    )

    label_max = np.full(
        n_recordings,
        np.iinfo(np.int64).min,
        dtype=np.int64,
    )

    np.minimum.at(
        label_min,
        inverse,
        y_true,
    )

    np.maximum.at(
        label_max,
        inverse,
        y_true,
    )

    inconsistent = np.flatnonzero(
        label_min != label_max
    )

    if len(inconsistent):

        bad_name = unique_recordings[
            inconsistent[0]
        ]

        raise ValueError(
            f"A gravação {bad_name!r} possui mais de um rótulo."
        )

    counts = np.bincount(
        inverse,
        minlength=n_recordings,
    ).astype(np.float32)

    score_sums = np.zeros(
        (n_recordings, scores.shape[1]),
        dtype=np.float32,
    )

    np.add.at(
        score_sums,
        inverse,
        scores,
    )

    aggregated_scores = (
        score_sums / counts[:, None]
    )

    aggregated_true = label_min

    aggregated_pred = (
        aggregated_scores
        .argmax(axis=1)
        .astype(np.int64)
    )

    return (
        aggregated_true,
        aggregated_pred,
        aggregated_scores,
    )


def evaluate_scores(
    model_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    recording_names: np.ndarray,
) -> dict[str, Any]:

    chunk_predictions = np.asarray(
        scores
    ).argmax(axis=1)

    chunk_metrics = calculate_metrics(
        y_true,
        chunk_predictions,
    )

    (
        recording_true,
        recording_pred,
        recording_scores,
    ) = aggregate_scores_by_recording(
        y_true,
        scores,
        recording_names,
    )

    recording_metrics = calculate_metrics(
        recording_true,
        recording_pred,
    )

    return {
        "model": model_name,
        "chunk": chunk_metrics,
        "recording": recording_metrics,
        "chunk_predictions": chunk_predictions,
        "recording_true": recording_true,
        "recording_predictions": recording_pred,
        "recording_scores": recording_scores,
        "recording_names": pd.unique(recording_names),
    }


def save_evaluation(
    model_name: str,
    split_name: str,
    y_true: np.ndarray,
    scores: np.ndarray,
    recording_names: np.ndarray,
    species_names: list[str],
) -> dict[str, Any]:

    result = evaluate_scores(
        model_name,
        y_true,
        scores,
        recording_names,
    )

    safe_name = (
        model_name.lower()
        .replace(" ", "_")
        .replace("/", "_")
    )

    split_result_dir = (
        RESULTS_DIR / split_name
    )

    split_result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_payload = {
        "model": model_name,
        "split": split_name,
        "chunk": result["chunk"],
        "recording": result["recording"],
    }

    with open(
        split_result_dir / f"{safe_name}_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics_payload,
            file,
            ensure_ascii=False,
            indent=2,
        )

    chunk_pred = result["chunk_predictions"]

    labels_union = np.union1d(
        y_true,
        chunk_pred,
    )

    report = classification_report(
        y_true,
        chunk_pred,
        labels=labels_union,
        target_names=[
            species_names[index]
            for index in labels_union
        ],
        output_dict=True,
        zero_division=0,
    )

    with open(
        split_result_dir
        / f"{safe_name}_chunk_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    recording_true = result["recording_true"]

    recording_pred = result["recording_predictions"]

    recording_labels_union = np.union1d(
        recording_true,
        recording_pred,
    )

    recording_report = classification_report(
        recording_true,
        recording_pred,
        labels=recording_labels_union,
        target_names=[
            species_names[index]
            for index in recording_labels_union
        ],
        output_dict=True,
        zero_division=0,
    )

    with open(
        split_result_dir
        / f"{safe_name}_recording_classification_report.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            recording_report,
            file,
            ensure_ascii=False,
            indent=2,
        )

    cm = confusion_matrix(
        y_true,
        chunk_pred,
        labels=np.arange(len(species_names)),
    )

    pd.DataFrame(
        cm,
        index=species_names,
        columns=species_names,
    ).to_csv(
        split_result_dir
        / f"{safe_name}_chunk_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    cm_recording = confusion_matrix(
        recording_true,
        recording_pred,
        labels=np.arange(len(species_names)),
    )

    pd.DataFrame(
        cm_recording,
        index=species_names,
        columns=species_names,
    ).to_csv(
        split_result_dir
        / f"{safe_name}_recording_confusion_matrix.csv",
        encoding="utf-8-sig",
    )

    chunk_predictions_df = pd.DataFrame({
        "filename": recording_names,
        "true_id": y_true,
        "predicted_id": chunk_pred,
        "true_species": [
            species_names[index]
            for index in y_true
        ],
        "predicted_species": [
            species_names[index]
            for index in chunk_pred
        ],
    })

    chunk_predictions_df.to_csv(
        split_result_dir
        / f"{safe_name}_chunk_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    recording_predictions_df = pd.DataFrame({
        "filename": result["recording_names"],
        "true_id": recording_true,
        "predicted_id": recording_pred,
        "true_species": [
            species_names[index]
            for index in recording_true
        ],
        "predicted_species": [
            species_names[index]
            for index in recording_pred
        ],
        "correct": recording_true == recording_pred,
    })

    recording_predictions_df.to_csv(
        split_result_dir
        / f"{safe_name}_recording_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"\n--- {model_name} | {split_name} ---"
    )

    print("Por chunk:")

    for metric, value in result["chunk"].items():

        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")

    print("Por gravação:")

    for metric, value in result["recording"].items():

        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")

    return result


# %% [markdown]
# ## 12. Linear SVM — baseline de Machine Learning clássico
#
# Os atributos MFCC, delta-MFCC e estatísticas Mel são calculados uma vez
# por shard e persistidos no Drive.
#
# O memmap completo usado no treinamento é reconstruído no SSD local.
# Assim, uma interrupção do Colab não exige recalcular todos os atributos.
# %%

def extract_handcrafted_features(
    mel_normalized: np.ndarray,
) -> np.ndarray:
    """Extrai estatísticas de MFCC, delta-MFCC e bandas Mel."""

    mel_normalized = np.asarray(
        mel_normalized,
        dtype=np.float32,
    )

    mel_db = (
        np.clip(mel_normalized, 0.0, 1.0)
        * TOP_DB
        - TOP_DB
    )

    mfcc = librosa.feature.mfcc(
        S=mel_db,
        n_mfcc=N_MFCC,
    )

    delta_mfcc = librosa.feature.delta(
        mfcc,
        order=1,
    )

    features = np.concatenate([
        mfcc.mean(axis=1),
        mfcc.std(axis=1),
        delta_mfcc.mean(axis=1),
        delta_mfcc.std(axis=1),
        mel_normalized.mean(axis=1),
        mel_normalized.std(axis=1),
    ])

    return features.astype(np.float32)


SVM_FEATURES_PER_SAMPLE = (
    4 * N_MFCC
) + (
    2 * N_MELS
)


SVM_FEATURE_CONFIG = {
    "version": 2,
    "n_mfcc": N_MFCC,
    "n_mels": N_MELS,
    "top_db": TOP_DB,
    "feature_definition": (
        "mfcc_mean_std_delta_mean_std_mel_mean_std"
    ),
    "dtype": "float32",
}


def build_svm_memmap(
    split_name: str,
    split_dir: Path,
    old_to_new_labels: dict[int, int],
) -> tuple[np.memmap, np.ndarray, np.ndarray, Path]:
    """
    Monta um memmap a partir de atributos por shard
    persistidos no Drive/SSD.
    """

    split_dir = Path(split_dir)

    x_files = sorted(
        split_dir.glob("X_*.npy")
    )

    manifest = pd.read_csv(
        split_dir / "manifest.csv"
    )

    cache_local = (
        SVM_CACHE_LOCAL_DIR / split_name
    )

    cache_persistent = (
        SVM_CACHE_PERSISTENT_DIR / split_name
    )

    cache_local.mkdir(
        parents=True,
        exist_ok=True,
    )

    cache_persistent.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_cache_metadata_path = (
        split_dir / "cache_metadata.json"
    )

    if not split_cache_metadata_path.is_file():
        raise FileNotFoundError(
            "Metadados do cache de áudio ausentes: "
            f"{split_cache_metadata_path}"
        )

    with open(
        split_cache_metadata_path,
        "r",
        encoding="utf-8",
    ) as file:

        source_cache_metadata = json.load(file)

    source_cache_signature = (
        source_cache_metadata.get("config_signature")
    )

    if not source_cache_signature:
        raise ValueError(
            "Assinatura do cache ausente em "
            f"{split_cache_metadata_path}"
        )

    old_label_ids = np.asarray(
        sorted(old_to_new_labels),
        dtype=np.int64,
    )

    valid_total = 0

    for x_file in x_files:

        y_file = split_dir / x_file.name.replace(
            "X_",
            "y_",
            1,
        )

        y_shard = np.load(
            y_file,
            mmap_mode="r",
        )

        valid_total += int(
            np.isin(
                y_shard,
                old_label_ids,
            ).sum()
        )

    if valid_total == 0:
        raise ValueError(
            f"Nenhuma amostra válida para SVM em {split_name}."
        )

    memmap_path = (
        LOCAL_WORK_ROOT
        / f"svm_features_{split_name}.npy"
    )

    X_memmap = np.lib.format.open_memmap(
        memmap_path,
        mode="w+",
        dtype=np.float32,
        shape=(
            valid_total,
            SVM_FEATURES_PER_SAMPLE,
        ),
    )

    y_values = np.empty(
        valid_total,
        dtype=np.int64,
    )

    filenames = np.empty(
        valid_total,
        dtype=object,
    )

    cursor = 0

    for shard_index, x_file in enumerate(
        tqdm(
            x_files,
            desc=f"Atributos SVM {split_name}",
        )
    ):

        y_file = split_dir / x_file.name.replace(
            "X_",
            "y_",
            1,
        )

        X_shard = np.load(
            x_file,
            mmap_mode="r",
        )

        y_shard = np.load(
            y_file,
            mmap_mode="r",
        ).astype(np.int64)

        shard_manifest = manifest.loc[
            manifest["shard_index"] == shard_index
        ].sort_values("row_in_shard")

        if len(shard_manifest) != len(y_shard):
            raise ValueError(
                f"Manifesto desalinhado em {x_file.name}."
            )

        feature_path = (
            cache_local
            / f"features_{shard_index:05d}.npy"
        )

        metadata_path = (
            cache_local
            / f"features_{shard_index:05d}.json"
        )

        drive_feature_path = (
            cache_persistent / feature_path.name
        )

        drive_metadata_path = (
            cache_persistent / metadata_path.name
        )

        signature_payload = {
            "feature_config": SVM_FEATURE_CONFIG,
            "source_cache_signature": source_cache_signature,
            "x_name": x_file.name,
            "x_size": x_file.stat().st_size,
            "y_size": y_file.stat().st_size,
            "rows": len(y_shard),
        }

        shard_signature = hashlib.sha256(
            json.dumps(
                signature_payload,
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        def feature_cache_is_valid(
            x_path: Path,
            meta_path: Path,
        ) -> bool:

            if (
                not x_path.is_file()
                or not meta_path.is_file()
            ):
                return False

            try:

                with open(
                    meta_path,
                    "r",
                    encoding="utf-8",
                ) as file:

                    meta = json.load(file)

                if meta.get("signature") != shard_signature:
                    return False

                mmap_features = np.load(
                    x_path,
                    mmap_mode="r",
                )

                return (
                    mmap_features.shape
                    == (
                        len(y_shard),
                        SVM_FEATURES_PER_SAMPLE,
                    )
                    and mmap_features.dtype == np.float32
                )

            except Exception:
                return False

        if not feature_cache_is_valid(
            feature_path,
            metadata_path,
        ):

            if feature_cache_is_valid(
                drive_feature_path,
                drive_metadata_path,
            ):

                atomic_copy_file(
                    drive_feature_path,
                    feature_path,
                )

                atomic_copy_file(
                    drive_metadata_path,
                    metadata_path,
                )

            else:

                print(
                    f"Extraindo atributos SVM "
                    f"do shard {shard_index:05d}..."
                )

                feature_array = np.empty(
                    (
                        len(y_shard),
                        SVM_FEATURES_PER_SAMPLE,
                    ),
                    dtype=np.float32,
                )

                for local_index in range(len(y_shard)):

                    feature_array[local_index] = (
                        extract_handcrafted_features(
                            X_shard[local_index]
                        )
                    )

                atomic_save_npy(
                    feature_path,
                    feature_array,
                )

                feature_meta = {
                    "signature": shard_signature,
                    "feature_config": SVM_FEATURE_CONFIG,
                    "rows": int(len(y_shard)),
                    "created_at_utc": pd.Timestamp.utcnow().isoformat(),
                }

                meta_tmp = metadata_path.with_name(
                    metadata_path.name + ".tmp"
                )

                with open(
                    meta_tmp,
                    "w",
                    encoding="utf-8",
                ) as file:

                    json.dump(
                        feature_meta,
                        file,
                        ensure_ascii=False,
                        indent=2,
                    )

                os.replace(
                    meta_tmp,
                    metadata_path,
                )

                atomic_copy_file(
                    feature_path,
                    drive_feature_path,
                )

                atomic_copy_file(
                    metadata_path,
                    drive_metadata_path,
                )

        # Garante que um cache válido no SSD também esteja no Drive.
        if (
            feature_cache_is_valid(
                feature_path,
                metadata_path,
            )
            and not feature_cache_is_valid(
                drive_feature_path,
                drive_metadata_path,
            )
        ):

            atomic_copy_file(
                feature_path,
                drive_feature_path,
            )

            atomic_copy_file(
                metadata_path,
                drive_metadata_path,
            )

        features_shard = np.load(
            feature_path,
            mmap_mode="r",
        )

        valid_local = np.flatnonzero(
            np.isin(
                y_shard,
                old_label_ids,
            )
        )

        n_valid = len(valid_local)

        next_cursor = cursor + n_valid

        X_memmap[cursor:next_cursor] = (
            features_shard[valid_local]
        )

        y_values[cursor:next_cursor] = np.asarray(
            [
                old_to_new_labels[int(value)]
                for value in y_shard[valid_local]
            ],
            dtype=np.int64,
        )

        shard_filenames = (
            shard_manifest["filename"]
            .astype(str)
            .to_numpy()
        )

        filenames[cursor:next_cursor] = (
            shard_filenames[valid_local]
        )

        cursor = next_cursor

    X_memmap.flush()

    if cursor != valid_total:
        raise RuntimeError(
            f"Contagem de atributos divergente em {split_name}."
        )

    print(
        f"{split_name}: {valid_total:,} chunks | "
        f"{SVM_FEATURES_PER_SAMPLE} atributos | "
        f"memmap temporário={memmap_path.name}; "
        "atributos por shard persistidos no Drive"
    )

    return (
        X_memmap,
        y_values,
        filenames,
        memmap_path,
    )


svm_model_path = MODEL_DIR / "linear_svm.joblib"

svm_metadata_path = (
    MODEL_DIR / "linear_svm_metadata.json"
)

svm_start = time.time()

svm_train_memmap_path = None
X_svm_train = None

svm_metadata = None

if svm_metadata_path.is_file():

    with open(
        svm_metadata_path,
        "r",
        encoding="utf-8",
    ) as file:

        svm_metadata = json.load(file)


svm_artifact_compatible = (
    LOAD_EXISTING_MODELS
    and not FORCE_RETRAIN_MODELS
    and svm_model_path.is_file()
    and svm_metadata is not None
    and svm_metadata.get("feature_config") == FEATURE_CONFIG
    and svm_metadata.get("active_species") == active_species
    and svm_metadata.get("num_classes") == NUM_CLASSES
)


if svm_artifact_compatible:

    print(
        "Carregando Linear SVM persistido; "
        "treinamento será ignorado."
    )

    svm_model = joblib.load(
        svm_model_path
    )

    svm_elapsed_seconds = float(
        svm_metadata.get(
            "training_and_feature_extraction_seconds",
            0.0,
        )
    )

    (
        X_svm_val,
        y_svm_val,
        svm_val_filenames,
        svm_val_memmap_path,
    ) = build_svm_memmap(
        "validation",
        LOCAL_PREPARED_DIR / "validation",
        old_to_new,
    )

else:

    print("Treinando Linear SVM...")

    (
        X_svm_train,
        y_svm_train,
        _,
        svm_train_memmap_path,
    ) = build_svm_memmap(
        "train",
        LOCAL_PREPARED_DIR / "train",
        old_to_new,
    )

    (
        X_svm_val,
        y_svm_val,
        svm_val_filenames,
        svm_val_memmap_path,
    ) = build_svm_memmap(
        "validation",
        LOCAL_PREPARED_DIR / "validation",
        old_to_new,
    )

    svm_model = Pipeline([
        ("scaler", StandardScaler()),
        (
            "classifier",
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=RANDOM_STATE,
                max_iter=8000,
            ),
        ),
    ])

    svm_model.fit(
        X_svm_train,
        y_svm_train,
    )

    svm_elapsed_seconds = (
        time.time() - svm_start
    )

    svm_tmp_path = svm_model_path.with_name(
        svm_model_path.name + ".tmp"
    )

    joblib.dump(
        svm_model,
        svm_tmp_path,
    )

    os.replace(
        svm_tmp_path,
        svm_model_path,
    )

    svm_metadata = {
        "feature_config": FEATURE_CONFIG,
        "active_species": active_species,
        "num_classes": int(NUM_CLASSES),
        "training_and_feature_extraction_seconds": float(
            svm_elapsed_seconds
        ),
        "saved_at_utc": pd.Timestamp.utcnow().isoformat(),
    }

    svm_meta_tmp = svm_metadata_path.with_name(
        svm_metadata_path.name + ".tmp"
    )

    with open(
        svm_meta_tmp,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            svm_metadata,
            file,
            ensure_ascii=False,
            indent=2,
            default=json_default,
        )

    os.replace(
        svm_meta_tmp,
        svm_metadata_path,
    )


svm_val_scores = svm_model.decision_function(
    X_svm_val
)

if svm_val_scores.ndim == 1:

    svm_val_scores = np.column_stack([
        -svm_val_scores,
        svm_val_scores,
    ])


svm_validation_result = save_evaluation(
    "Linear SVM",
    "validation",
    y_svm_val,
    svm_val_scores,
    svm_val_filenames,
    active_species,
)

svm_validation_result[
    "training_and_feature_extraction_seconds"
] = float(svm_elapsed_seconds)


del X_svm_val

if X_svm_train is not None:
    del X_svm_train

gc.collect()


for path in [
    svm_train_memmap_path,
    svm_val_memmap_path,
]:

    if path is not None and path.exists():
        path.unlink(missing_ok=True)


# %% [markdown]
# ## 13. CompactBirdCNN com PyTorch
#
# A arquitetura reduz o custo computacional em relação à CNN anterior:
#
# - Uma convolução por bloco.
# - Canais 16 → 32 → 64.
# - Adaptive Average Pooling.
# - Classificador linear compacto.
#
# São preservados:
#
# - Entrada Mel de um canal.
# - Loss ponderada por classe.
# - Mixed Precision na GPU.
# - Seleção pelo F1 Macro por gravação na validação.
# %%

class CompactConvBlock(nn.Module):
    """Bloco convolucional leve: uma convolução por estágio."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
    ):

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

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.block(x)


class CompactBirdCNN(nn.Module):
    """CNN compacta para reduzir custo sem alterar os Mel shards."""

    def __init__(self, num_classes: int):

        super().__init__()

        self.features = nn.Sequential(
            CompactConvBlock(1, 16, dropout=0.05),
            CompactConvBlock(16, 32, dropout=0.08),
            CompactConvBlock(32, 64, dropout=0.10),
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, 1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.30),
            nn.Linear(64, num_classes),
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        return self.classifier(
            self.pool(
                self.features(x)
            )
        )


random.seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)
torch.manual_seed(RANDOM_STATE)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_STATE)


cnn_model = CompactBirdCNN(
    NUM_CLASSES
).to(DEVICE)


if (
    DEVICE.type == "cuda"
    and USE_CHANNELS_LAST
):

    cnn_model = cnn_model.to(
        memory_format=torch.channels_last
    )


criterion = nn.CrossEntropyLoss(
    weight=class_weights_tensor
)


optimizer = torch.optim.AdamW(
    cnn_model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
)


scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    factor=0.5,
    patience=SCHEDULER_PATIENCE,
)


amp_enabled = DEVICE.type == "cuda"

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=amp_enabled,
)


print(
    f"Mixed Precision habilitada: {amp_enabled}"
)

print(
    "Parâmetros treináveis:",
    f"{sum(p.numel() for p in cnn_model.parameters() if p.requires_grad):,}",
)


# %% [markdown]
# ### 13.1 Funções de treino e inferência
#
# - `torch.inference_mode()` reduz overhead na validação.
# - A loss é acumulada no dispositivo e transferida ao final.
# - Os tempos são medidos com sincronização CUDA nos limites das fases.
# - A inferência é cronometrada separadamente do cálculo de métricas.
# %%

def synchronize_device() -> None:

    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def move_batch_to_device(
    inputs: torch.Tensor,
    labels: torch.Tensor,
):

    inputs = inputs.to(
        DEVICE,
        non_blocking=PIN_MEMORY,
    )

    labels = labels.to(
        DEVICE,
        non_blocking=PIN_MEMORY,
    )

    if (
        DEVICE.type == "cuda"
        and USE_CHANNELS_LAST
    ):

        inputs = inputs.contiguous(
            memory_format=torch.channels_last
        )

    return inputs, labels


def run_cnn_inference(
    model: nn.Module,
    loader: DataLoader,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Retorna:
    - y_true
    - probabilidades
    - loss média
    - tempo exclusivo de inferência
    """

    model.eval()

    total_loss = torch.zeros(
        (),
        device=DEVICE,
        dtype=torch.float64,
    )

    total_items = 0

    all_true = []
    all_probabilities = []

    synchronize_device()

    inference_start = time.perf_counter()

    with torch.inference_mode():

        for inputs, labels in loader:

            inputs, labels = move_batch_to_device(
                inputs,
                labels,
            )

            if amp_enabled:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):

                    logits = model(inputs)

                    loss = criterion(
                        logits,
                        labels,
                    )

            else:

                logits = model(inputs)

                loss = criterion(
                    logits,
                    labels,
                )

            probabilities = torch.softmax(
                logits.float(),
                dim=1,
            )

            batch_size = labels.size(0)

            total_loss += (
                loss.detach().double()
                * batch_size
            )

            total_items += batch_size

            all_true.append(
                labels.cpu().numpy()
            )

            all_probabilities.append(
                probabilities.cpu().numpy()
            )

    synchronize_device()

    inference_seconds = (
        time.perf_counter() - inference_start
    )

    if not all_true:
        raise ValueError(
            "DataLoader de inferência vazio."
        )

    y_true = np.concatenate(
        all_true
    ).astype(np.int64)

    scores = np.concatenate(
        all_probabilities
    ).astype(np.float32)

    mean_loss = float(
        (total_loss / max(total_items, 1)).cpu()
    )

    return (
        y_true,
        scores,
        mean_loss,
        float(inference_seconds),
    )


# %% [markdown]
# ### 13.2 Treinamento com seleção do checkpoint por gravação
#
# Cada época mede separadamente:
#
# - Treino, incluindo DataLoader e forward/backward.
# - Inferência da validação.
# - Agregação e métricas por gravação.
# - Tempo total da época.
#
# Não há sincronização CUDA por batch para evitar overhead desnecessário.
#
# O checkpoint de retomada preserva:
#
# - Modelo.
# - Otimizador.
# - Scheduler.
# - GradScaler.
# - Estados RNG.
# - Estado do gerador do DataLoader.
# - Histórico e melhor métrica de validação.
# %%

best_model_path = (
    MODEL_DIR / "compact_cnn_best.pt"
)

cnn_final_path = (
    MODEL_DIR / "compact_cnn_selected.pt"
)

resume_path = (
    MODEL_DIR / "compact_cnn_resume.pt"
)

cnn_metadata_path = (
    MODEL_DIR / "compact_cnn_training_metadata.json"
)

history_path = (
    RESULTS_DIR / "compact_cnn_training_history.csv"
)


cnn_training_config = {
    "architecture": "CompactBirdCNN_v2_weighted_loss",
    "num_classes": int(NUM_CLASSES),
    "active_species": list(active_species),
    "feature_config": FEATURE_CONFIG,
    "learning_rate": float(LEARNING_RATE),
    "weight_decay": float(WEIGHT_DECAY),
    "batch_size": int(BATCH_SIZE),
    "scheduler_patience": int(SCHEDULER_PATIENCE),
    "early_stopping_patience": int(EARLY_STOPPING_PATIENCE),
    "spec_augment": bool(USE_SPEC_AUGMENT),
    "spec_augment_noise_std": float(SPEC_AUGMENT_NOISE_STD),
    "mixup": bool(USE_MIXUP),
    "mixup_alpha": float(MIXUP_ALPHA),
    "mixup_probability": float(MIXUP_PROBABILITY),
    "channels_last": bool(USE_CHANNELS_LAST),
    "train_sampler": "shard_local_batches_v1",
}


def atomic_torch_save(
    payload: dict[str, Any],
    destination: Path,
) -> None:

    temporary = destination.with_name(
        destination.name + ".tmp"
    )

    torch.save(
        payload,
        temporary,
    )

    os.replace(
        temporary,
        destination,
    )


def load_torch_checkpoint(
    path: Path,
) -> dict[str, Any]:

    try:

        return torch.load(
            path,
            map_location=DEVICE,
            weights_only=False,
        )

    except TypeError:

        return torch.load(
            path,
            map_location=DEVICE,
        )


def checkpoint_is_compatible(
    checkpoint: dict[str, Any],
) -> bool:

    return (
        checkpoint.get("num_classes") == NUM_CLASSES
        and checkpoint.get("active_species") == active_species
        and checkpoint.get("feature_config") == FEATURE_CONFIG
        and (
            checkpoint.get("training_config") is None
            or checkpoint.get("training_config") == cnn_training_config
        )
    )


best_recording_f1 = -np.inf
best_validation_loss = np.inf

epochs_without_improvement = 0

history = []

start_epoch = 1

elapsed_before_resume = 0.0

training_finished = False

checkpoint = None


if FORCE_RETRAIN_MODELS:

    print(
        "FORCE_RETRAIN_MODELS=True: "
        "iniciando treinamento CNN do zero."
    )

    for stale_path in [
        resume_path,
        best_model_path,
        cnn_final_path,
        cnn_metadata_path,
    ]:

        stale_path.unlink(
            missing_ok=True
        )


if (
    LOAD_EXISTING_MODELS
    and not FORCE_RETRAIN_MODELS
    and resume_path.is_file()
):

    resume_checkpoint = load_torch_checkpoint(
        resume_path
    )

    if not checkpoint_is_compatible(
        resume_checkpoint
    ):

        raise ValueError(
            "O checkpoint compact_cnn_resume.pt "
            "não corresponde às classes/features atuais. "
            "Defina FORCE_RETRAIN_MODELS=True para iniciar do zero."
        )

    print(
        "Checkpoint completo encontrado. "
        "Restaurando o estado da CNN..."
    )

    cnn_model.load_state_dict(
        resume_checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        resume_checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        resume_checkpoint["scheduler_state_dict"]
    )

    saved_scaler_state = (
        resume_checkpoint.get(
            "scaler_state_dict",
            {},
        )
    )

    if amp_enabled and saved_scaler_state:

        scaler.load_state_dict(
            saved_scaler_state
        )

    start_epoch = (
        int(resume_checkpoint["epoch"]) + 1
    )

    best_recording_f1 = float(
        resume_checkpoint["best_recording_f1"]
    )

    best_validation_loss = float(
        resume_checkpoint["best_validation_loss"]
    )

    epochs_without_improvement = int(
        resume_checkpoint["epochs_without_improvement"]
    )

    history = resume_checkpoint.get(
        "history",
        [],
    )

    elapsed_before_resume = float(
        resume_checkpoint.get(
            "elapsed_seconds",
            0.0,
        )
    )

    training_finished = bool(
        resume_checkpoint.get(
            "early_stopped",
            False,
        )
    )

    if resume_checkpoint.get("python_rng_state") is not None:

        random.setstate(
            resume_checkpoint["python_rng_state"]
        )

    if resume_checkpoint.get("numpy_rng_state") is not None:

        np.random.set_state(
            resume_checkpoint["numpy_rng_state"]
        )

    if resume_checkpoint.get("torch_rng_state") is not None:

        torch.set_rng_state(
            resume_checkpoint["torch_rng_state"].cpu()
        )

    if (
        torch.cuda.is_available()
        and resume_checkpoint.get("cuda_rng_state_all")
    ):

        try:

            torch.cuda.set_rng_state_all(
                resume_checkpoint["cuda_rng_state_all"]
            )

        except Exception as error:

            print(
                "Aviso: não foi possível restaurar RNG CUDA: "
                f"{error}"
            )

    if resume_checkpoint.get("loader_generator_state") is not None:

        generator.set_state(
            resume_checkpoint["loader_generator_state"]
        )

    print(
        f"Checkpoint da época {start_epoch - 1} restaurado. "
        f"Próxima época: {start_epoch}."
    )


elif (
    LOAD_EXISTING_MODELS
    and not FORCE_RETRAIN_MODELS
    and cnn_final_path.is_file()
):

    print(
        "Modelo CNN final encontrado. "
        "Pulando treinamento."
    )

    checkpoint = load_torch_checkpoint(
        cnn_final_path
    )

    if not checkpoint_is_compatible(checkpoint):

        raise ValueError(
            "compact_cnn_selected.pt não corresponde "
            "às classes/features atuais. "
            "Defina FORCE_RETRAIN_MODELS=True para treinar novamente."
        )

    cnn_model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    training_finished = True

    if history_path.is_file():

        history = pd.read_csv(
            history_path
        ).to_dict(orient="records")

    if cnn_metadata_path.is_file():

        with open(
            cnn_metadata_path,
            "r",
            encoding="utf-8",
        ) as file:

            old_cnn_metadata = json.load(file)

        elapsed_before_resume = float(
            old_cnn_metadata.get(
                "training_seconds",
                0.0,
            )
        )

    best_recording_f1 = float(
        checkpoint.get(
            "best_validation_recording_f1_macro",
            -np.inf,
        )
    )

    best_validation_loss = float(
        checkpoint.get(
            "best_validation_loss",
            np.inf,
        )
    )


cnn_session_start = time.time()


def maybe_apply_mixup(
    inputs: torch.Tensor,
    labels: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Aplica MixUp opcional.

    Retorna:
    - entradas misturadas;
    - labels originais;
    - labels permutados;
    - lambda da mistura.
    """

    if (
        not USE_MIXUP
        or np.random.random() >= MIXUP_PROBABILITY
        or len(labels) < 2
    ):

        return (
            inputs,
            labels,
            labels,
            1.0,
        )

    lam = float(
        np.random.beta(
            MIXUP_ALPHA,
            MIXUP_ALPHA,
        )
    )

    permutation = torch.randperm(
        len(labels),
        device=labels.device,
    )

    mixed_inputs = (
        lam * inputs
        + (1.0 - lam) * inputs[permutation]
    )

    return (
        mixed_inputs,
        labels,
        labels[permutation],
        lam,
    )


def save_cnn_resume_checkpoint(
    epoch: int,
    early_stopped: bool,
) -> None:

    payload = {
        "checkpoint_format_version": 1,
        "epoch": int(epoch),
        "model_state_dict": cnn_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "num_classes": int(NUM_CLASSES),
        "active_species": list(active_species),
        "old_to_new": old_to_new,
        "feature_config": FEATURE_CONFIG,
        "training_config": cnn_training_config,
        "best_recording_f1": float(best_recording_f1),
        "best_validation_loss": float(best_validation_loss),
        "epochs_without_improvement": int(
            epochs_without_improvement
        ),
        "early_stopped": bool(early_stopped),
        "history": history,
        "elapsed_seconds": float(
            elapsed_before_resume
            + (time.time() - cnn_session_start)
        ),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None
        ),
        "loader_generator_state": generator.get_state(),
        "saved_at_utc": pd.Timestamp.utcnow().isoformat(),
    }

    atomic_torch_save(
        payload,
        resume_path,
    )


if not training_finished:

    print(
        f"Iniciando/retomando treinamento CNN em {DEVICE}."
    )

    print(
        f"Próxima época: {start_epoch} | "
        f"Total configurado: {EPOCHS}"
    )

    for epoch in range(
        start_epoch,
        EPOCHS + 1,
    ):

        epoch_start = time.perf_counter()

        cnn_model.train()

        running_loss = torch.zeros(
            (),
            device=DEVICE,
            dtype=torch.float64,
        )

        processed_items = 0

        synchronize_device()

        train_start = time.perf_counter()

        for inputs, labels in tqdm(
            train_loader,
            desc=f"Época {epoch}/{EPOCHS}",
            leave=False,
        ):

            inputs, labels = move_batch_to_device(
                inputs,
                labels,
            )

            if USE_SPEC_AUGMENT:

                inputs = specaugment_batch(
                    inputs
                )

            (
                inputs,
                labels_a,
                labels_b,
                mixup_lambda,
            ) = maybe_apply_mixup(
                inputs,
                labels,
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            if amp_enabled:

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):

                    logits = cnn_model(inputs)

                    if mixup_lambda < 1.0:

                        loss = (
                            mixup_lambda
                            * criterion(logits, labels_a)
                            + (1.0 - mixup_lambda)
                            * criterion(logits, labels_b)
                        )

                    else:

                        loss = criterion(
                            logits,
                            labels,
                        )

            else:

                logits = cnn_model(inputs)

                if mixup_lambda < 1.0:

                    loss = (
                        mixup_lambda
                        * criterion(logits, labels_a)
                        + (1.0 - mixup_lambda)
                        * criterion(logits, labels_b)
                    )

                else:

                    loss = criterion(
                        logits,
                        labels,
                    )

            scaler.scale(loss).backward()

            scaler.step(optimizer)

            scaler.update()

            batch_size = labels.size(0)

            running_loss += (
                loss.detach().double()
                * batch_size
            )

            processed_items += batch_size

        synchronize_device()

        train_seconds = (
            time.perf_counter() - train_start
        )

        train_loss = float(
            (
                running_loss
                / max(processed_items, 1)
            ).cpu()
        )

        (
            val_true,
            val_scores,
            val_loss,
            validation_inference_seconds,
        ) = run_cnn_inference(
            cnn_model,
            validation_loader,
        )

        metrics_start = time.perf_counter()

        val_result = evaluate_scores(
            "CompactBirdCNN",
            val_true,
            val_scores,
            validation_dataset.recording_names,
        )

        validation_metrics_seconds = (
            time.perf_counter() - metrics_start
        )

        val_chunk_f1 = (
            val_result["chunk"]["f1_macro"]
        )

        val_recording_f1 = (
            val_result["recording"]["f1_macro"]
        )

        val_recording_accuracy = (
            val_result["recording"]["accuracy"]
        )

        learning_rate_used = float(
            optimizer.param_groups[0]["lr"]
        )

        scheduler.step(val_loss)

        synchronize_device()

        epoch_seconds = (
            time.perf_counter() - epoch_start
        )

        history_row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "validation_loss": float(val_loss),
            "validation_chunk_f1_macro": float(val_chunk_f1),
            "validation_recording_f1_macro": float(
                val_recording_f1
            ),
            "validation_recording_accuracy": float(
                val_recording_accuracy
            ),
            "learning_rate": float(learning_rate_used),
            "train_seconds": float(train_seconds),
            "validation_inference_seconds": float(
                validation_inference_seconds
            ),
            "validation_metrics_seconds": float(
                validation_metrics_seconds
            ),
            "epoch_seconds": float(epoch_seconds),
        }

        history.append(history_row)

        print(
            f"Época {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"chunk_F1={val_chunk_f1:.4f} | "
            f"recording_F1={val_recording_f1:.4f} | "
            f"lr={learning_rate_used:.6g}\n"
            f"  treino={train_seconds:.1f}s | "
            f"validação/inferência="
            f"{validation_inference_seconds:.1f}s | "
            f"agregação/métricas="
            f"{validation_metrics_seconds:.1f}s | "
            f"total={epoch_seconds:.1f}s"
        )

        improved = (
            val_recording_f1 > best_recording_f1
            or (
                np.isclose(
                    val_recording_f1,
                    best_recording_f1,
                )
                and val_loss < best_validation_loss
            )
        )

        if improved:

            best_recording_f1 = float(
                val_recording_f1
            )

            best_validation_loss = float(
                val_loss
            )

            epochs_without_improvement = 0

            best_payload = {
                "checkpoint_format_version": 1,
                "model_state_dict": cnn_model.state_dict(),
                "num_classes": int(NUM_CLASSES),
                "active_species": list(active_species),
                "old_to_new": old_to_new,
                "best_epoch": int(epoch),
                "best_validation_recording_f1_macro": float(
                    best_recording_f1
                ),
                "best_validation_loss": float(
                    best_validation_loss
                ),
                "feature_config": FEATURE_CONFIG,
                "training_config": cnn_training_config,
            }

            atomic_torch_save(
                best_payload,
                best_model_path,
            )

        else:

            epochs_without_improvement += 1

        early_stopped_now = (
            epochs_without_improvement
            >= EARLY_STOPPING_PATIENCE
        )

        save_cnn_resume_checkpoint(
            epoch,
            early_stopped=early_stopped_now,
        )

        if early_stopped_now:

            print(
                "Early stopping: sem melhora no "
                "F1 Macro por gravação por "
                f"{EARLY_STOPPING_PATIENCE} épocas."
            )

            training_finished = True

            break


cnn_training_seconds = (
    elapsed_before_resume
    + (time.time() - cnn_session_start)
)


if best_model_path.is_file():

    checkpoint = load_torch_checkpoint(
        best_model_path
    )

elif cnn_final_path.is_file():

    checkpoint = load_torch_checkpoint(
        cnn_final_path
    )

else:

    raise RuntimeError(
        "Não existe compact_cnn_best.pt/compact_cnn_selected.pt."
    )


if not checkpoint_is_compatible(checkpoint):

    raise ValueError(
        "O melhor checkpoint da CNN não é compatível "
        "com a configuração atual."
    )


cnn_model.load_state_dict(
    checkpoint["model_state_dict"]
)


history_df = pd.DataFrame(history)

if not history_df.empty:

    history_tmp = history_path.with_name(
        history_path.name + ".tmp"
    )

    history_df.to_csv(
        history_tmp,
        index=False,
    )

    os.replace(
        history_tmp,
        history_path,
    )

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(14, 4),
    )

    axes[0].plot(
        history_df["epoch"],
        history_df["train_loss"],
        label="Treino",
    )

    axes[0].plot(
        history_df["epoch"],
        history_df["validation_loss"],
        label="Validação",
    )

    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss por época")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        history_df["epoch"],
        history_df["validation_recording_f1_macro"],
        label="F1 Macro por gravação",
    )

    axes[1].plot(
        history_df["epoch"],
        history_df["validation_chunk_f1_macro"],
        label="F1 Macro por chunk",
    )

    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("F1 Macro")
    axes[1].set_title("F1 Macro na validação")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "cnn_training_curves.png",
        dpi=160,
    )

    plt.show()


if best_model_path.is_file():

    shutil.copy2(
        best_model_path,
        cnn_final_path,
    )


cnn_metadata = {
    "training_seconds": float(cnn_training_seconds),
    "best_epoch": int(checkpoint["best_epoch"]),
    "best_validation_recording_f1_macro": float(
        checkpoint["best_validation_recording_f1_macro"]
    ),
    "training_config": cnn_training_config,
    "saved_at_utc": pd.Timestamp.utcnow().isoformat(),
}


cnn_meta_tmp = cnn_metadata_path.with_name(
    cnn_metadata_path.name + ".tmp"
)

with open(
    cnn_meta_tmp,
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        cnn_metadata,
        file,
        ensure_ascii=False,
        indent=2,
        default=json_default,
    )

os.replace(
    cnn_meta_tmp,
    cnn_metadata_path,
)


print(
    f"Tempo acumulado CompactBirdCNN: "
    f"{cnn_training_seconds:.1f} s"
)

print(
    f"Melhor época: {checkpoint['best_epoch']}"
)

print(
    "Melhor F1 Macro de gravação: "
    f"{checkpoint['best_validation_recording_f1_macro']:.4f}"
)


# %% [markdown]
# ### 13.3 Avaliação da CNN na validação
# %%

(
    cnn_val_true,
    cnn_val_scores,
    cnn_val_loss,
    cnn_val_inference_seconds,
) = run_cnn_inference(
    cnn_model,
    validation_loader,
)


cnn_validation_result = save_evaluation(
    "CompactBirdCNN",
    "validation",
    cnn_val_true,
    cnn_val_scores,
    validation_dataset.recording_names,
    active_species,
)

cnn_validation_result["training_seconds"] = float(
    cnn_training_seconds
)

cnn_validation_result["best_epoch"] = int(
    checkpoint["best_epoch"]
)


# %% [markdown]
# ## 14. Comparação de modelos na validação e seleção
#
# A seleção do modelo utiliza exclusivamente o F1 Macro por gravação
# calculado no conjunto de validação.
#
# O teste não participa da seleção.
# %%

validation_comparison = pd.DataFrame([
    {
        "model": "Linear SVM",
        "chunk_accuracy": svm_validation_result["chunk"]["accuracy"],
        "chunk_f1_macro": svm_validation_result["chunk"]["f1_macro"],
        "recording_accuracy": svm_validation_result["recording"]["accuracy"],
        "recording_f1_macro": svm_validation_result["recording"]["f1_macro"],
        "time_seconds": svm_validation_result[
            "training_and_feature_extraction_seconds"
        ],
    },
    {
        "model": "CompactBirdCNN",
        "chunk_accuracy": cnn_validation_result["chunk"]["accuracy"],
        "chunk_f1_macro": cnn_validation_result["chunk"]["f1_macro"],
        "recording_accuracy": cnn_validation_result["recording"]["accuracy"],
        "recording_f1_macro": cnn_validation_result["recording"]["f1_macro"],
        "time_seconds": cnn_validation_result["training_seconds"],
    },
])


validation_comparison = (
    validation_comparison
    .sort_values(
        "recording_f1_macro",
        ascending=False,
    )
    .reset_index(drop=True)
)


display(
    validation_comparison.style.format({
        "chunk_accuracy": "{:.4f}",
        "chunk_f1_macro": "{:.4f}",
        "recording_accuracy": "{:.4f}",
        "recording_f1_macro": "{:.4f}",
        "time_seconds": "{:.1f}",
    })
)


validation_comparison.to_csv(
    RESULTS_DIR / "validation_model_comparison.csv",
    index=False,
)


selected_model_name = str(
    validation_comparison.iloc[0]["model"]
)


# O teste só é conectado a um DataLoader após a seleção via validação.
test_dataset = NpyShardDataset(
    LOCAL_PREPARED_DIR / "test",
    old_to_new,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    **loader_kwargs,
)


print(
    f"Chunks teste carregados para avaliação final: "
    f"{len(test_dataset):,}"
)

print(
    f"Modelo selecionado pela validação: "
    f"{selected_model_name}"
)

print(
    "Critério: maior F1 Macro por gravação "
    "no conjunto de validação."
)


fig, axes = plt.subplots(
    1,
    2,
    figsize=(12, 4),
)


validation_comparison.set_index("model")[
    ["chunk_f1_macro", "recording_f1_macro"]
].plot(
    kind="bar",
    ax=axes[0],
    rot=0,
)

axes[0].set_ylim(0, 1)
axes[0].set_title("F1 Macro: chunk vs. gravação")
axes[0].set_ylabel("F1 Macro")
axes[0].grid(axis="y", alpha=0.25)


validation_comparison.set_index("model")[
    "time_seconds"
].plot(
    kind="bar",
    ax=axes[1],
    rot=0,
)

axes[1].set_title("Tempo de treinamento e extração")
axes[1].set_ylabel("Segundos")
axes[1].grid(axis="y", alpha=0.25)


plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "validation_model_comparison.png",
    dpi=160,
)

plt.show()


# %% [markdown]
# ## 15. Avaliação final no conjunto de teste
#
# O modelo foi escolhido pela validação.
# O conjunto de teste é utilizado apenas nesta etapa.
# %%

if selected_model_name == "Linear SVM":

    svm_test_start = time.time()

    (
        X_svm_test,
        y_svm_test,
        svm_test_filenames,
        svm_test_memmap_path,
    ) = build_svm_memmap(
        "test",
        LOCAL_PREPARED_DIR / "test",
        old_to_new,
    )

    svm_test_scores = svm_model.decision_function(
        X_svm_test
    )

    if svm_test_scores.ndim == 1:

        svm_test_scores = np.column_stack([
            -svm_test_scores,
            svm_test_scores,
        ])

    final_test_result = save_evaluation(
        "Linear SVM",
        "test",
        y_svm_test,
        svm_test_scores,
        svm_test_filenames,
        active_species,
    )

    final_test_result["inference_seconds"] = float(
        time.time() - svm_test_start
    )

    del X_svm_test

    gc.collect()

    if (
        "svm_test_memmap_path" in locals()
        and svm_test_memmap_path.exists()
    ):

        svm_test_memmap_path.unlink(
            missing_ok=True
        )


elif selected_model_name == "CompactBirdCNN":

    (
        test_true,
        test_scores,
        test_loss,
        test_inference_seconds,
    ) = run_cnn_inference(
        cnn_model,
        test_loader,
    )

    final_test_result = save_evaluation(
        "CompactBirdCNN",
        "test",
        test_true,
        test_scores,
        test_dataset.recording_names,
        active_species,
    )

    final_test_result["test_loss"] = float(
        test_loss
    )

    final_test_result["inference_seconds"] = float(
        test_inference_seconds
    )


else:

    raise ValueError(
        f"Modelo selecionado desconhecido: {selected_model_name}"
    )


# %% [markdown]
# ## 16. Resumo final e artefatos
# %%

test_summary = {
    "selected_model": selected_model_name,
    "selection_metric": (
        "recording_level_f1_macro_on_validation"
    ),
    "validation_comparison": (
        validation_comparison.to_dict(
            orient="records"
        )
    ),
    "test_chunk_metrics": final_test_result["chunk"],
    "test_recording_metrics": final_test_result["recording"],
    "split_recordings": {
        "train": int(len(train_df)),
        "validation": int(len(val_df)),
        "test": int(len(test_df)),
    },
    "split_chunks": {
        "train": int(train_chunks),
        "validation": int(validation_chunks),
        "test": int(test_chunks),
    },
    "num_model_classes": int(NUM_CLASSES),
    "classes_train_only_due_to_low_recording_count": (
        train_only_classes
    ),
    "feature_config": FEATURE_CONFIG,
}


with open(
    RESULTS_DIR / "final_experiment_summary.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        test_summary,
        file,
        ensure_ascii=False,
        indent=2,
        default=json_default,
    )


with open(
    RESULTS_DIR / "selected_model.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        {
            "selected_model": selected_model_name,
            "selection_metric": (
                "recording_level_f1_macro_on_validation"
            ),
            "validation_recording_f1_macro": float(
                validation_comparison.iloc[0][
                    "recording_f1_macro"
                ]
            ),
            "test_recording_f1_macro": float(
                final_test_result["recording"]["f1_macro"]
            ),
            "feature_config": FEATURE_CONFIG,
        },
        file,
        ensure_ascii=False,
        indent=2,
        default=json_default,
    )


print("=" * 65)
print("RESUMO FINAL — BIRDCLEF 2024")
print("=" * 65)

print(
    f"Modelo selecionado: {selected_model_name}"
)

print("\nValidação — F1 Macro por gravação:")

print(
    f"  SVM: "
    f"{svm_validation_result['recording']['f1_macro']:.4f}"
)

print(
    f"  CompactBirdCNN: "
    f"{cnn_validation_result['recording']['f1_macro']:.4f}"
)

print("\nTeste — métricas por chunk:")

for name, value in final_test_result["chunk"].items():

    if isinstance(value, float):
        print(f"  {name}: {value:.4f}")
    else:
        print(f"  {name}: {value}")

print("\nTeste — métricas por gravação:")

for name, value in final_test_result["recording"].items():

    if isinstance(value, float):
        print(f"  {name}: {value:.4f}")
    else:
        print(f"  {name}: {value}")

print(
    f"\nModelos (Drive): {MODEL_DIR.resolve()}"
)

print(
    f"Resultados (Drive): {RESULTS_DIR.resolve()}"
)

print("Experimento concluído.")