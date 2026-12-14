from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copia checkpoint e configuração de inferência do experimento Colab."
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help=(
            "Pasta do experimento no formato .../experiments/<RUN_NAME>, "
            "contendo models/compact_bird_cnn_best.pt e inference_config.json."
        ),
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Pasta raiz do projeto Streamlit (padrão: raiz deste starter).",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    source_checkpoint = run_dir / "models" / "compact_bird_cnn_best.pt"
    source_config = run_dir / "inference_config.json"

    missing = [path for path in [source_checkpoint, source_config] if not path.is_file()]
    if missing:
        missing_text = "\n".join(f"- {path}" for path in missing)
        raise SystemExit(
            "Artefatos não encontrados. Confira o caminho do experimento:\n" + missing_text
        )

    with source_config.open("r", encoding="utf-8") as file:
        config = json.load(file)
    if not config.get("class_names") or not config.get("feature_config"):
        raise SystemExit("inference_config.json não contém class_names e feature_config válidos.")

    destination_models = project_root / "artifacts" / "models"
    destination_models.mkdir(parents=True, exist_ok=True)
    destination_config = project_root / "artifacts" / "inference_config.json"
    destination_checkpoint = destination_models / "compact_bird_cnn_best.pt"

    shutil.copy2(source_checkpoint, destination_checkpoint)
    shutil.copy2(source_config, destination_config)

    print("Artefatos preparados para a aplicação:")
    print(f"- {destination_checkpoint}")
    print(f"- {destination_config}")
    print("Use os dois arquivos do mesmo experimento.")


if __name__ == "__main__":
    main()
