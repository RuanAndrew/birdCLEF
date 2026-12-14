"""Leitura e padronização de gravações de áudio para inferência."""

from __future__ import annotations

from io import BytesIO

import librosa
import numpy as np
import soundfile as sf


def read_audio_bytes(
    audio_bytes: bytes,
    *,
    target_sample_rate: int,
) -> tuple[np.ndarray, int]:
    """Decodifica bytes de áudio, converte para mono e reamostra.

    A conversão para mono por média dos canais e a reamostragem com
    ``librosa.resample`` reproduzem o procedimento usado na preparação do
    áudio no notebook BirdCLEF.

    Args:
        audio_bytes: Conteúdo binário de um arquivo suportado pelo libsndfile.
        target_sample_rate: Taxa de amostragem que será usada pelo modelo.

    Returns:
        Tupla ``(waveform, sample_rate)`` com waveform mono ``float32``.

    Raises:
        ValueError: Se os bytes forem inválidos, o áudio estiver vazio ou a
            taxa de amostragem de destino for inválida.
    """
    if not isinstance(audio_bytes, (bytes, bytearray)) or not audio_bytes:
        raise ValueError("O arquivo de áudio está vazio ou não contém bytes válidos.")
    if target_sample_rate <= 0:
        raise ValueError("target_sample_rate precisa ser maior que zero.")

    try:
        waveform, original_sample_rate = sf.read(
            BytesIO(audio_bytes),
            dtype="float32",
            always_2d=False,
        )
    except (RuntimeError, OSError, ValueError) as exc:
        raise ValueError(
            "Não foi possível decodificar o áudio. Utilize WAV, FLAC, OGG ou AIFF."
        ) from exc

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim > 1:
        waveform = waveform.mean(axis=1, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError("O arquivo não contém uma forma de onda mono válida.")
    if not np.isfinite(waveform).all():
        raise ValueError("O áudio contém valores não finitos e não pode ser processado.")

    original_sample_rate = int(original_sample_rate)
    if original_sample_rate != int(target_sample_rate):
        waveform = librosa.resample(
            waveform,
            orig_sr=original_sample_rate,
            target_sr=int(target_sample_rate),
        )

    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.size == 0:
        raise ValueError("O áudio ficou vazio após a reamostragem.")

    return waveform, int(target_sample_rate)
