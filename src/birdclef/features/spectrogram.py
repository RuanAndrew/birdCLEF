"""Segmentação, Mel Spectrograms e cache em shards NumPy."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Iterator

import librosa
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from birdclef.config import (
    AUDIO_DIR,
    CHUNK_SAMPLES,
    FEATURE_CACHE_DIR,
    FEATURE_CONFIG,
    FMAX,
    FMIN,
    HOP_LENGTH,
    MIN_VALID_CHUNK_SECONDS,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    SHARD_SIZE,
    TOP_DB,
    EXPECTED_FRAMES,
)
from birdclef.data.loading import resolve_audio_path


def _resolve_feature_config(feature_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Resolve parâmetros para manter compatibilidade com configs do notebook."""
    config = dict(FEATURE_CONFIG)
    if feature_config is not None:
        config.update(feature_config)

    sample_rate = int(config.get("sample_rate", SAMPLE_RATE))
    chunk_seconds = float(config.get("chunk_seconds", CHUNK_SAMPLES / SAMPLE_RATE))
    n_mels = int(config.get("n_mels", N_MELS))
    n_fft = int(config.get("n_fft", N_FFT))
    hop_length = int(config.get("hop_length", HOP_LENGTH))
    min_valid_seconds = float(
        config.get("min_valid_chunk_seconds", MIN_VALID_CHUNK_SECONDS)
    )

    if sample_rate <= 0 or chunk_seconds <= 0:
        raise ValueError("sample_rate e chunk_seconds precisam ser positivos.")
    if n_mels <= 0 or n_fft <= 0 or hop_length <= 0:
        raise ValueError("n_mels, n_fft e hop_length precisam ser positivos.")
    if min_valid_seconds < 0:
        raise ValueError("min_valid_chunk_seconds não pode ser negativo.")

    config["sample_rate"] = sample_rate
    config["chunk_seconds"] = chunk_seconds
    config["chunk_samples"] = int(round(sample_rate * chunk_seconds))
    config["n_mels"] = n_mels
    config["n_fft"] = n_fft
    config["hop_length"] = hop_length
    config["min_valid_chunk_seconds"] = min_valid_seconds
    config["fmin"] = float(config.get("fmin", FMIN))
    config["fmax"] = float(config.get("fmax", sample_rate / 2))
    config["top_db"] = float(config.get("top_db", TOP_DB))
    config["expected_frames"] = 1 + config["chunk_samples"] // hop_length
    return config


def split_audio_into_chunks(
    audio: np.ndarray,
    feature_config: dict[str, Any] | None = None,
) -> Iterator[tuple[int, np.ndarray, int, int]]:
    """Gera segmentos não sobrepostos com padding à direita no último trecho.

    Cada item contém índice, áudio padronizado, número de amostras válidas e
    quantidade de amostras adicionadas por padding. ``feature_config`` permite
    reproduzir os parâmetros registrados no experimento que gerou o checkpoint.
    """
    config = _resolve_feature_config(feature_config)
    audio = np.asarray(audio)
    if audio.ndim != 1:
        raise ValueError("O áudio deve estar em mono (array unidimensional).")
    if audio.size == 0:
        return

    chunk_samples = config["chunk_samples"]
    sample_rate = config["sample_rate"]
    min_valid_seconds = config["min_valid_chunk_seconds"]

    for chunk_index, start in enumerate(range(0, len(audio), chunk_samples)):
        raw_chunk = audio[start:start + chunk_samples]
        valid_samples = len(raw_chunk)
        if valid_samples / sample_rate < min_valid_seconds:
            continue

        padding_samples = chunk_samples - valid_samples
        if padding_samples:
            chunk = np.pad(raw_chunk, (0, padding_samples), mode="constant")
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
    feature_config: dict[str, Any] | None = None,
) -> np.ndarray:
    """Extrai Mel Spectrogram no mesmo formato normalizado usado no treinamento."""
    config = _resolve_feature_config(feature_config)
    audio = np.asarray(audio, dtype=np.float32)
    expected_shape = (config["chunk_samples"],)
    if audio.shape != expected_shape:
        raise ValueError(f"Chunk com shape {audio.shape}; esperado {expected_shape}.")

    n_mels = config["n_mels"]
    expected_frames = config["expected_frames"]
    top_db = config["top_db"]
    if np.max(np.abs(audio)) < 1e-8:
        return np.zeros((n_mels, expected_frames), dtype=np.float32)

    mel_power = librosa.feature.melspectrogram(
        y=audio,
        sr=config["sample_rate"],
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        n_mels=n_mels,
        fmin=config["fmin"],
        fmax=config["fmax"],
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel_power, ref=np.max, top_db=top_db)
    mel_normalized = np.clip((mel_db + top_db) / top_db, 0.0, 1.0)

    if mel_normalized.shape[1] < expected_frames:
        missing_frames = expected_frames - mel_normalized.shape[1]
        mel_normalized = np.pad(
            mel_normalized,
            ((0, 0), (0, missing_frames)),
            mode="constant",
        )
    elif mel_normalized.shape[1] > expected_frames:
        mel_normalized = mel_normalized[:, :expected_frames]

    return mel_normalized.astype(np.float32, copy=False)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Tipo não serializável: {type(value)}")


def atomic_save_npy(path: Path, array: np.ndarray) -> None:
    """Salva um array NumPy em arquivo temporário e troca atomicamente."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("wb") as file:
        np.save(file, array)
    os.replace(temporary_path, path)


def build_cache_signature(
    dataframe: pd.DataFrame,
    audio_dir: Path = AUDIO_DIR,
    feature_config: dict[str, Any] | None = None,
) -> str:
    """Gera assinatura de configuração, metadados e arquivos de áudio."""
    required = {"filename", "primary_label", "label_id", "rating"}
    missing = required - set(dataframe.columns)
    if missing:
        raise ValueError(f"Colunas necessárias para o cache ausentes: {sorted(missing)}")

    records: list[dict[str, Any]] = []
    ordered = dataframe.sort_values("filename")
    for row in ordered.itertuples(index=False):
        filename = str(getattr(row, "filename"))
        audio_path = resolve_audio_path(filename, audio_dir)
        if not audio_path.is_file():
            raise FileNotFoundError(f"Áudio não encontrado: {audio_path}")
        stat = audio_path.stat()
        records.append({
            "filename": filename,
            "primary_label": str(getattr(row, "primary_label")),
            "label_id": int(getattr(row, "label_id")),
            "rating": float(getattr(row, "rating")),
            "audio_size_bytes": int(stat.st_size),
            "audio_mtime_ns": int(stat.st_mtime_ns),
        })

    payload = {
        "feature_config": feature_config or FEATURE_CONFIG,
        "records": records,
    }
    canonical = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        default=_json_default,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _split_cache_dir(split_name: str, cache_dir: Path) -> Path:
    if split_name not in {"train", "validation", "test"}:
        raise ValueError(f"Split inválido: {split_name}")
    return Path(cache_dir) / split_name


def validate_feature_cache(
    split_name: str,
    dataframe: pd.DataFrame,
    cache_dir: Path = FEATURE_CACHE_DIR,
    audio_dir: Path = AUDIO_DIR,
) -> int | None:
    """Retorna a quantidade de chunks se o cache estiver completo e compatível."""
    split_dir = _split_cache_dir(split_name, cache_dir)
    metadata_path = split_dir / "cache_metadata.json"
    manifest_path = split_dir / "manifest.csv"
    if not metadata_path.is_file() or not manifest_path.is_file():
        return None

    try:
        with metadata_path.open("r", encoding="utf-8") as file:
            cache_metadata = json.load(file)

        expected_signature = build_cache_signature(dataframe, audio_dir)
        if cache_metadata.get("config_signature") != expected_signature:
            return None
        if cache_metadata.get("processing_errors", 0) != 0:
            return None
        if cache_metadata.get("expected_recordings") != len(dataframe):
            return None

        x_files = sorted(split_dir.glob("X_*.npy"))
        y_files = sorted(split_dir.glob("y_*.npy"))
        if not x_files or len(x_files) != len(y_files):
            return None

        total_chunks = 0
        for index, (x_file, y_file) in enumerate(zip(x_files, y_files)):
            expected_name = f"{index:05d}"
            if x_file.stem != f"X_{expected_name}" or y_file.stem != f"y_{expected_name}":
                return None
            X = np.load(x_file, mmap_mode="r")
            y = np.load(y_file, mmap_mode="r")
            if X.ndim != 3 or X.shape[1:] != (N_MELS, EXPECTED_FRAMES):
                return None
            if y.ndim != 1 or len(X) != len(y):
                return None
            if not np.issubdtype(y.dtype, np.integer):
                return None
            total_chunks += len(y)

        manifest = pd.read_csv(manifest_path)
        required_manifest = {
            "filename", "primary_label", "label_id", "shard_index",
            "row_in_shard", "valid_samples", "padding_samples",
        }
        if not required_manifest.issubset(manifest.columns):
            return None
        expected_files = set(dataframe["filename"].astype(str))
        if len(manifest) != total_chunks:
            return None
        if set(manifest["filename"].astype(str)) != expected_files:
            return None
        if manifest["filename"].nunique() != len(dataframe):
            return None
        if cache_metadata.get("total_chunks") != total_chunks:
            return None
        return total_chunks
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _remove_generated_cache_files(split_dir: Path) -> None:
    patterns = (
        "X_*.npy", "y_*.npy", "manifest_shard_*.csv", "shard_*.complete",
        "manifest.csv", "cache_metadata.json", "processing_errors.csv",
    )
    for pattern in patterns:
        for path in split_dir.glob(pattern):
            if path.is_file():
                path.unlink()
    for path in split_dir.glob("*.tmp"):
        if path.is_file():
            path.unlink()


def save_features_for_split(
    dataframe: pd.DataFrame,
    split_name: str,
    force: bool = False,
    cache_dir: Path = FEATURE_CACHE_DIR,
    audio_dir: Path = AUDIO_DIR,
    shard_size: int = SHARD_SIZE,
) -> int:
    """Extrai características em shards com retomada por gravação confirmada.

    Os shards são gravados em três etapas (X, y e manifesto). O marcador
    `.complete` é escrito por último e funciona como confirmação do shard.
    Gravações não são divididas entre shards.
    """
    if shard_size < 1:
        raise ValueError("shard_size deve ser maior que zero.")
    split_dir = _split_cache_dir(split_name, cache_dir)
    split_dir.mkdir(parents=True, exist_ok=True)
    signature = build_cache_signature(dataframe, audio_dir)
    resume_metadata_path = split_dir / "resume_metadata.json"

    if force:
        _remove_generated_cache_files(split_dir)
    elif resume_metadata_path.is_file():
        with resume_metadata_path.open("r", encoding="utf-8") as file:
            previous = json.load(file)
        if previous.get("config_signature") != signature:
            _remove_generated_cache_files(split_dir)
    elif list(split_dir.glob("X_*.npy")):
        # Formato antigo sem journal por shard: reconstrução única e segura.
        _remove_generated_cache_files(split_dir)

    resume_payload = {
        "split": split_name,
        "config_signature": signature,
        "feature_config": FEATURE_CONFIG,
        "updated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    resume_tmp = resume_metadata_path.with_name(resume_metadata_path.name + ".tmp")
    with resume_tmp.open("w", encoding="utf-8") as file:
        json.dump(resume_payload, file, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(resume_tmp, resume_metadata_path)

    for temporary in split_dir.glob("*.tmp"):
        if temporary.is_file():
            temporary.unlink()

    expected_files = set(dataframe["filename"].astype(str))
    completed_recordings: set[str] = set()
    total_chunks = 0
    next_shard_index = 0

    # Recupera apenas a sequência contínua de shards completos e válidos.
    while True:
        index = next_shard_index
        x_path = split_dir / f"X_{index:05d}.npy"
        y_path = split_dir / f"y_{index:05d}.npy"
        manifest_path = split_dir / f"manifest_shard_{index:05d}.csv"
        marker_path = split_dir / f"shard_{index:05d}.complete"
        if not marker_path.is_file():
            break

        try:
            if not (x_path.is_file() and y_path.is_file() and manifest_path.is_file()):
                raise ValueError("Arquivos do shard incompletos.")
            X = np.load(x_path, mmap_mode="r")
            y = np.load(y_path, mmap_mode="r")
            manifest_part = pd.read_csv(manifest_path)
            if X.ndim != 3 or X.shape[1:] != (N_MELS, EXPECTED_FRAMES):
                raise ValueError("Shape de X inválido.")
            if y.ndim != 1 or len(X) != len(y) or len(manifest_part) != len(y):
                raise ValueError("Dimensões de X, y e manifesto incompatíveis.")
            if set(manifest_part["shard_index"].astype(int)) != {index}:
                raise ValueError("Índice de shard inconsistente.")
            if sorted(manifest_part["row_in_shard"].astype(int)) != list(range(len(y))):
                raise ValueError("row_in_shard não é contínuo.")
            shard_files = set(manifest_part["filename"].astype(str))
            if not shard_files.issubset(expected_files):
                raise ValueError("Shard contém gravações fora do split atual.")
            if completed_recordings.intersection(shard_files):
                raise ValueError("Uma gravação aparece em mais de um shard.")

            completed_recordings.update(shard_files)
            total_chunks += len(y)
            next_shard_index += 1
        except Exception as error:
            print(f"[{split_name}] Shard {index:05d} inválido: {error}")
            break

    # Descarta shards órfãos/parciais e tudo que vier após uma lacuna.
    for pattern in ("X_*.npy", "y_*.npy", "manifest_shard_*.csv", "shard_*.complete"):
        for path in split_dir.glob(pattern):
            try:
                index = int(path.name.split("_")[-1].split(".")[0])
            except ValueError:
                continue
            if index >= next_shard_index:
                path.unlink(missing_ok=True)

    if completed_recordings:
        print(
            f"[{split_name}] Retomando: {len(completed_recordings):,}/"
            f"{len(expected_files):,} gravações confirmadas."
        )

    feature_buffer: list[np.ndarray] = []
    label_buffer: list[int] = []
    metadata_buffer: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    shard_index = next_shard_index

    def flush_shard() -> None:
        nonlocal shard_index, total_chunks
        if not feature_buffer:
            return

        X_shard = np.stack(feature_buffer).astype(np.float32, copy=False)
        y_shard = np.asarray(label_buffer, dtype=np.int32)
        x_path = split_dir / f"X_{shard_index:05d}.npy"
        y_path = split_dir / f"y_{shard_index:05d}.npy"
        part_path = split_dir / f"manifest_shard_{shard_index:05d}.csv"
        marker_path = split_dir / f"shard_{shard_index:05d}.complete"

        atomic_save_npy(x_path, X_shard)
        atomic_save_npy(y_path, y_shard)

        part = pd.DataFrame(metadata_buffer)
        part_tmp = part_path.with_name(part_path.name + ".tmp")
        part.to_csv(part_tmp, index=False)
        os.replace(part_tmp, part_path)

        marker_tmp = marker_path.with_name(marker_path.name + ".tmp")
        with marker_tmp.open("w", encoding="utf-8") as file:
            json.dump({
                "shard_index": shard_index,
                "chunks": len(y_shard),
                "recordings": int(part["filename"].nunique()),
                "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            }, file, ensure_ascii=False, indent=2)
        os.replace(marker_tmp, marker_path)

        total_chunks += len(y_shard)
        print(
            f"[{split_name}] shard {shard_index:05d}: {len(y_shard):,} chunks, "
            f"{part['filename'].nunique():,} gravações."
        )
        feature_buffer.clear()
        label_buffer.clear()
        metadata_buffer.clear()
        shard_index += 1

    iterator = tqdm(
        dataframe.itertuples(index=False),
        total=len(dataframe),
        desc=f"Processando {split_name}",
    )
    for row in iterator:
        row_data = row._asdict()
        filename = str(row_data["filename"])
        if filename in completed_recordings:
            continue

        try:
            audio_path = resolve_audio_path(filename, audio_dir)
            audio, _ = librosa.load(audio_path, sr=SAMPLE_RATE, mono=True)
            if audio.size == 0:
                raise ValueError("Arquivo de áudio vazio.")

            # Processa a gravação por completo antes de adicioná-la ao buffer.
            recording_features: list[tuple[np.ndarray, int, int, int]] = []
            for chunk_index, chunk, valid_samples, padding_samples in split_audio_into_chunks(audio):
                mel = extract_normalized_mel(chunk)
                recording_features.append((mel, chunk_index, valid_samples, padding_samples))

            if not recording_features:
                raise ValueError("A gravação não gerou chunks.")

            for mel, chunk_index, valid_samples, padding_samples in recording_features:
                row_in_shard = len(feature_buffer)
                feature_buffer.append(mel)
                label_buffer.append(int(row_data["label_id"]))
                author = row_data.get("author", "")
                if pd.isna(author):
                    author = ""
                metadata_buffer.append({
                    "filename": filename,
                    "primary_label": str(row_data["primary_label"]),
                    "label_id": int(row_data["label_id"]),
                    "rating": float(row_data["rating"]),
                    "author": str(author),
                    "chunk_index": int(chunk_index),
                    "valid_samples": int(valid_samples),
                    "valid_seconds": float(valid_samples / SAMPLE_RATE),
                    "padding_samples": int(padding_samples),
                    "padding_ratio": float(padding_samples / CHUNK_SAMPLES),
                    "shard_index": int(shard_index),
                    "row_in_shard": int(row_in_shard),
                })

            # Fecha o shard apenas depois da gravação inteira.
            if len(feature_buffer) >= shard_size:
                flush_shard()

        except Exception as error:
            errors.append({"filename": filename, "error": repr(error)})
            print(f"Erro em {filename}: {error}")

    flush_shard()

    if errors:
        pd.DataFrame(errors).to_csv(split_dir / "processing_errors.csv", index=False)
        raise RuntimeError(
            f"{len(errors)} gravações falharam em {split_name}. "
            "Os shards confirmados foram preservados; execute novamente para tentar "
            "as gravações pendentes e consulte processing_errors.csv."
        )

    manifest_parts = sorted(split_dir.glob("manifest_shard_*.csv"))
    if not manifest_parts:
        raise RuntimeError(f"Nenhum shard foi gerado para {split_name}.")

    manifest = pd.concat(
        [pd.read_csv(path) for path in manifest_parts],
        ignore_index=True,
    )
    manifest_files = set(manifest["filename"].astype(str))
    if manifest_files != expected_files:
        missing = expected_files - manifest_files
        extra = manifest_files - expected_files
        raise RuntimeError(
            f"Manifesto incompleto em {split_name}: {len(missing)} ausentes, "
            f"{len(extra)} inesperadas."
        )
    if manifest["filename"].nunique() != len(expected_files):
        raise RuntimeError("O manifesto contém gravações repetidas ou inconsistentes.")

    manifest_path = split_dir / "manifest.csv"
    manifest_tmp = manifest_path.with_name(manifest_path.name + ".tmp")
    manifest.to_csv(manifest_tmp, index=False)
    os.replace(manifest_tmp, manifest_path)
    (split_dir / "processing_errors.csv").unlink(missing_ok=True)

    cache_metadata = {
        "split": split_name,
        "config_signature": signature,
        "feature_config": FEATURE_CONFIG,
        "expected_recordings": int(len(dataframe)),
        "processed_recordings": int(manifest["filename"].nunique()),
        "total_chunks": int(len(manifest)),
        "shards": int(len(manifest_parts)),
        "processing_errors": 0,
        "feature_shape_per_chunk": [N_MELS, EXPECTED_FRAMES],
        "created_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "resumable": True,
    }
    metadata_path = split_dir / "cache_metadata.json"
    metadata_tmp = metadata_path.with_name(metadata_path.name + ".tmp")
    with metadata_tmp.open("w", encoding="utf-8") as file:
        json.dump(cache_metadata, file, ensure_ascii=False, indent=2, default=_json_default)
    os.replace(metadata_tmp, metadata_path)

    print(
        f"[{split_name}] Cache concluído: {len(expected_files):,} gravações, "
        f"{len(manifest):,} chunks, {len(manifest_parts)} shards."
    )
    return int(len(manifest))


def process_or_reuse_chunks(
    dataframe: pd.DataFrame,
    split_name: str,
    force: bool = False,
    cache_dir: Path = FEATURE_CACHE_DIR,
    audio_dir: Path = AUDIO_DIR,
) -> int:
    """Reutiliza um cache íntegro ou processa/retoma o split."""
    if not force:
        existing = validate_feature_cache(
            split_name,
            dataframe,
            cache_dir=cache_dir,
            audio_dir=audio_dir,
        )
        if existing is not None:
            print(f"[{split_name}] Reutilizando cache válido: {existing:,} chunks.")
            return existing

    return save_features_for_split(
        dataframe,
        split_name,
        force=force,
        cache_dir=cache_dir,
        audio_dir=audio_dir,
    )
