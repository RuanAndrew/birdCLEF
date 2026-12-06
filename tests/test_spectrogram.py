import numpy as np
import pytest

from birdclef.config import CHUNK_SAMPLES, EXPECTED_FRAMES, N_MELS, SAMPLE_RATE
from birdclef.features.spectrogram import (
    extract_normalized_mel,
    split_audio_into_chunks,
)


def test_split_audio_produces_fixed_chunks_and_padding():
    audio = np.zeros(CHUNK_SAMPLES + SAMPLE_RATE, dtype=np.float32)
    chunks = list(split_audio_into_chunks(audio))

    assert len(chunks) == 2
    assert chunks[0][1].shape == (CHUNK_SAMPLES,)
    assert chunks[0][2] == CHUNK_SAMPLES
    assert chunks[0][3] == 0
    assert chunks[1][2] == SAMPLE_RATE
    assert chunks[1][3] == CHUNK_SAMPLES - SAMPLE_RATE


def test_extract_normalized_mel_shape_and_range():
    audio = np.zeros(CHUNK_SAMPLES, dtype=np.float32)
    mel = extract_normalized_mel(audio)

    assert mel.shape == (N_MELS, EXPECTED_FRAMES)
    assert mel.dtype == np.float32
    assert np.all(mel == 0.0)


def test_extract_normalized_mel_rejects_wrong_shape():
    with pytest.raises(ValueError, match="Chunk com shape"):
        extract_normalized_mel(np.zeros(100, dtype=np.float32))
