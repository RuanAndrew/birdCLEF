from pathlib import Path

import pandas as pd
import pytest

from birdclef.data.preprocessing import (
    clean_metadata,
    encode_labels,
    split_metadata_by_species,
)


def test_clean_metadata_filters_rating_and_duplicates(tmp_path: Path):
    audio_dir = tmp_path / "audio"
    audio_dir.mkdir()
    (audio_dir / "a.wav").write_bytes(b"audio")
    (audio_dir / "b.wav").write_bytes(b"audio")

    dataframe = pd.DataFrame({
        "filename": ["a.wav", "b.wav", "a.wav"],
        "rating": [4.0, 2.0, 4.5],
        "primary_label": ["species_a", "species_b", "species_a"],
    })

    clean = clean_metadata(
        dataframe,
        audio_dir=audio_dir,
        min_rating=3.5,
        verify_files=True,
    )

    assert len(clean) == 1
    assert clean.iloc[0]["filename"] == "a.wav"
    assert clean.iloc[0]["rating"] == 4.0
    assert "audio_path" not in clean.columns


def test_encode_labels_is_deterministic():
    dataframe = pd.DataFrame({
        "primary_label": ["zebra_finch", "blackbird", "zebra_finch"]
    })
    encoded, mapping = encode_labels(dataframe)

    assert mapping == {"blackbird": 0, "zebra_finch": 1}
    assert encoded["label_id"].tolist() == [1, 0, 1]


def test_split_has_no_recording_overlap():
    rows = []
    for label_id, species in enumerate(("species_a", "species_b")):
        for index in range(10):
            rows.append({
                "filename": f"{species}_{index}.wav",
                "primary_label": species,
                "label_id": label_id,
            })
    dataframe = pd.DataFrame(rows)

    train, validation, test, train_only = split_metadata_by_species(
        dataframe,
        validation_size=0.2,
        test_size=0.2,
        random_state=42,
    )

    train_files = set(train.filename)
    validation_files = set(validation.filename)
    test_files = set(test.filename)
    assert train_files.isdisjoint(validation_files)
    assert train_files.isdisjoint(test_files)
    assert validation_files.isdisjoint(test_files)
    assert train_files | validation_files | test_files == set(dataframe.filename)
    assert train_only == []


def test_split_requires_label_id():
    dataframe = pd.DataFrame({
        "filename": ["a.wav", "b.wav", "c.wav"],
        "primary_label": ["species_a"] * 3,
    })
    with pytest.raises(ValueError, match="encode_labels"):
        split_metadata_by_species(dataframe, 0.15, 0.15)
