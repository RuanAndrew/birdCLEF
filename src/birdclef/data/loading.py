"""Download e carregamento dos dados da competição BirdCLEF 2024."""

from __future__ import annotations

import os
import subprocess
import zipfile
from pathlib import Path

import pandas as pd

from birdclef.config import (
    AUDIO_DIR,
    COMPETITION_NAME,
    METADATA_PATH,
    RAW_DATA_DIR,
    ZIP_PATH,
)


def configure_kaggle_token() -> None:
    """Carrega KAGGLE_API_TOKEN dos Secrets do Colab, se disponível.

    Fora do Colab, a CLI do Kaggle pode utilizar ~/.kaggle/kaggle.json.
    O token nunca é gravado nos arquivos do projeto.
    """
    if os.environ.get("KAGGLE_API_TOKEN"):
        return

    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        token = userdata.get("KAGGLE_API_TOKEN")
        if token:
            os.environ["KAGGLE_API_TOKEN"] = token
    except Exception:
        # Ausência do módulo/secret é esperada em ambientes locais.
        return


def _safe_extract_zip(archive: zipfile.ZipFile, destination: Path) -> None:
    """Extrai um ZIP impedindo caminhos que escapem do diretório de destino."""
    destination_resolved = destination.resolve()
    for member in archive.infolist():
        target = (destination / member.filename).resolve()
        if target != destination_resolved and destination_resolved not in target.parents:
            raise ValueError(f"Caminho inseguro encontrado no ZIP: {member.filename}")
    archive.extractall(destination)


def ensure_competition_dataset() -> None:
    """Baixa e extrai a competição quando os metadados ou áudios não existem."""
    if METADATA_PATH.is_file() and AUDIO_DIR.is_dir():
        print("Dataset BirdCLEF encontrado localmente. Download ignorado.")
        return

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    configure_kaggle_token()

    command = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        COMPETITION_NAME,
        "-p",
        str(RAW_DATA_DIR),
    ]

    print("Baixando a competição BirdCLEF 2024...")
    try:
        subprocess.run(command, check=True)
    except FileNotFoundError as error:
        raise RuntimeError(
            "Kaggle CLI não encontrada. Instale com `pip install kaggle` "
            "e configure suas credenciais."
        ) from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            "Falha no download. Verifique as credenciais e aceite as regras "
            "da competição BirdCLEF 2024 no Kaggle."
        ) from error

    archive_path = ZIP_PATH
    if not archive_path.is_file():
        candidates = sorted(RAW_DATA_DIR.glob("*.zip"))
        if not candidates:
            raise FileNotFoundError(
                f"Nenhum arquivo ZIP foi encontrado em {RAW_DATA_DIR}."
            )
        archive_path = candidates[0]

    print(f"Extraindo {archive_path.name}...")
    with zipfile.ZipFile(archive_path) as archive:
        _safe_extract_zip(archive, RAW_DATA_DIR)

    if not METADATA_PATH.is_file() or not AUDIO_DIR.is_dir():
        raise FileNotFoundError(
            "A extração terminou, mas train_metadata.csv ou train_audio/ "
            "não foi encontrado no local esperado. Verifique a estrutura do ZIP."
        )


def load_metadata(path: Path = METADATA_PATH) -> pd.DataFrame:
    """Carrega e valida as colunas essenciais dos metadados."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Metadados não encontrados: {path}")

    dataframe = pd.read_csv(path)
    required_columns = {"filename", "rating", "primary_label"}
    missing = required_columns - set(dataframe.columns)
    if missing:
        raise ValueError(f"Colunas obrigatórias ausentes: {sorted(missing)}")

    return dataframe


def resolve_audio_path(filename: str, audio_dir: Path = AUDIO_DIR) -> Path:
    """Resolve o caminho de um arquivo usando seu nome relativo no dataset."""
    candidate = (Path(audio_dir) / str(filename)).resolve()
    root = Path(audio_dir).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"Nome de arquivo inválido: {filename!r}")
    return candidate
