from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
import soundfile as sf
import torch

from birdclef.data.audio import read_audio_bytes
from birdclef.modeling.inference import predict_recording
from birdclef.modeling.model import CompactBirdCNN, load_artifacts


@pytest.fixture
def feature_config() -> dict[str, float | int]:
    return {
        "sample_rate": 32_000,
        "chunk_seconds": 5,
        "min_valid_chunk_seconds": 1.0,
        "n_mels": 128,
        "n_fft": 2048,
        "hop_length": 512,
        "fmin": 0,
        "fmax": 16_000,
        "top_db": 80,
    }


@pytest.fixture
def synthetic_audio() -> tuple[np.ndarray, int]:
    sample_rate = 32_000
    duration_seconds = 6
    time = np.linspace(
        0,
        duration_seconds,
        sample_rate * duration_seconds,
        endpoint=False,
    )
    waveform = 0.5 * np.sin(2 * np.pi * 1000 * time)
    return waveform.astype(np.float32), sample_rate


@pytest.fixture
def dummy_checkpoint(tmp_path, feature_config):
    class_names = [f"species_{index}" for index in range(4)]
    model = CompactBirdCNN(num_classes=len(class_names))
    checkpoint_path = tmp_path / "compact_bird_cnn_test.pt"
    config_path = tmp_path / "inference_config.json"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_name": "CompactBirdCNN",
            "run_name": "pytest-synthetic",
            "class_names": class_names,
            "num_classes": len(class_names),
            "best_epoch": 2,
        },
        checkpoint_path,
    )
    import json

    config_path.write_text(
        json.dumps(
            {
                "model_name": "CompactBirdCNN",
                "class_names": class_names,
                "feature_config": feature_config,
            }
        ),
        encoding="utf-8",
    )
    return checkpoint_path, config_path, class_names


def test_read_audio_bytes_converts_stereo_to_mono_and_resamples():
    source_rate = 44_100
    duration = 1
    time = np.linspace(0, duration, source_rate, endpoint=False)
    left = np.sin(2 * np.pi * 440 * time)
    right = np.sin(2 * np.pi * 880 * time)
    stereo = np.column_stack([left, right]).astype(np.float32)

    buffer = BytesIO()
    sf.write(buffer, stereo, source_rate, format="WAV")

    waveform, sample_rate = read_audio_bytes(
        buffer.getvalue(),
        target_sample_rate=32_000,
    )

    assert waveform.ndim == 1
    assert waveform.dtype == np.float32
    assert sample_rate == 32_000
    assert abs(len(waveform) - 32_000) <= 2


def test_read_audio_bytes_rejects_empty_content():
    with pytest.raises(ValueError, match="vazio"):
        read_audio_bytes(b"", target_sample_rate=32_000)


def test_load_artifacts_and_predict_recording(
    synthetic_audio,
    dummy_checkpoint,
    feature_config,
):
    waveform, sample_rate = synthetic_audio
    checkpoint_path, config_path, class_names = dummy_checkpoint

    model, loaded_classes, loaded_config, device, metadata = load_artifacts(
        checkpoint_path,
        config_path,
    )

    result = predict_recording(
        audio=waveform,
        sample_rate=sample_rate,
        model=model,
        class_names=loaded_classes,
        feature_config=loaded_config,
        device=device,
        batch_size=2,
    )

    assert loaded_classes == class_names
    assert metadata["run_name"] == "pytest-synthetic"
    assert result["num_chunks"] == 2
    assert len(result["ranking"]) == len(class_names)
    assert set(result["chunk_prediction_counts"]) == set(class_names)

    probabilities = np.asarray(
        [item["probability"] for item in result["ranking"]],
        dtype=np.float32,
    )
    assert np.all(probabilities >= 0.0)
    assert np.all(probabilities <= 1.0)
    assert np.isclose(probabilities.sum(), 1.0, atol=1e-5)
    assert sum(result["chunk_prediction_counts"].values()) == 2


def test_predict_recording_rejects_sample_rate_mismatch(
    synthetic_audio,
    dummy_checkpoint,
):
    waveform, sample_rate = synthetic_audio
    checkpoint_path, config_path, _ = dummy_checkpoint
    model, class_names, feature_config, device, _ = load_artifacts(
        checkpoint_path,
        config_path,
    )

    with pytest.raises(ValueError, match="precisa estar"):
        predict_recording(
            audio=waveform,
            sample_rate=sample_rate // 2,
            model=model,
            class_names=class_names,
            feature_config=feature_config,
            device=device,
        )


def test_load_artifacts_rejects_class_order_mismatch(
    tmp_path,
    feature_config,
):
    import json

    classes = ["bird_a", "bird_b", "bird_c"]
    model = CompactBirdCNN(num_classes=len(classes))
    checkpoint_path = tmp_path / "model.pt"
    config_path = tmp_path / "config.json"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": classes,
            "num_classes": len(classes),
        },
        checkpoint_path,
    )
    config_path.write_text(
        json.dumps(
            {
                "class_names": list(reversed(classes)),
                "feature_config": feature_config,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="ordem das classes"):
        load_artifacts(checkpoint_path, config_path)
