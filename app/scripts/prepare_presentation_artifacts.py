from __future__ import annotations

import argparse
import shutil
from pathlib import Path


FILES_TO_COPY = {
    "metadata": [
        "selected_metadata.csv",
        "train_metadata.csv",
        "validation_metadata.csv",
        "test_metadata.csv",
        "split_summary.csv",
        "class_to_id.json",
    ],
    "results": [
        "training_history.csv",
        "test_metrics.json",
        "test_classification_report.json",
        "test_confusion_matrix.csv",
        "final_diagnostics.png",
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copia metadados e resultados do Colab usados pelo site de apresentação."
    )
    parser.add_argument(
        "run_dir",
        type=Path,
        help="Pasta do experimento .../experiments/<RUN_NAME>.",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Pasta raiz do projeto Streamlit.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    copied = []
    missing = []

    for category, filenames in FILES_TO_COPY.items():
        source_dir = run_dir / category
        destination_dir = project_root / "artifacts" / "presentation" / category
        destination_dir.mkdir(parents=True, exist_ok=True)

        for filename in filenames:
            source = source_dir / filename
            if not source.is_file():
                missing.append(source)
                continue
            destination = destination_dir / filename
            shutil.copy2(source, destination)
            copied.append(destination)

    print(f"Arquivos copiados: {len(copied)}")
    for path in copied:
        print(f"- {path}")

    if missing:
        print("\nArquivos ainda não disponíveis (serão ignorados pela apresentação):")
        for path in missing:
            print(f"- {path}")


if __name__ == "__main__":
    main()
