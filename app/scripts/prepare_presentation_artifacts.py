from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

BASE_FILES_TO_COPY = {
    "metadata": [
        "selected_metadata.csv", "train_metadata.csv", "validation_metadata.csv",
        "test_metadata.csv", "split_summary.csv", "class_to_id.json",
    ],
    "results": [
        "training_history.csv", "test_metrics.json", "test_classification_report.json",
        "test_confusion_matrix.csv", "final_diagnostics.png",
    ],
}

COMPARISON_FILES_TO_COPY = {
    "metadata": [
        "comparison_config.json", "original_class_distribution.csv",
        "filtered_class_distribution.csv", "selected_class_distribution.csv",
        "selection_summary.json", "source_excluded_recordings.csv",
        "documented_exclusions.csv", "documented_extraction_exclusions.csv",
    ],
    "results": [
        "hyperparameter_search.csv", "model_comparison_validation.csv",
        "model_comparison_test.csv", "per_species_f1_test.csv",
        "top_confusions_compact_bird_cnn_test.csv", "model_comparison.png",
        "confusion_matrix_compact_bird_cnn_test.png", "test_evaluation_complete.json",
        "cnn_config_A_history.csv", "cnn_config_B_history.csv", "cnn_config_C_history.csv",
    ],
}

COMPARISON_REQUIRED = {
    "metadata": ["comparison_config.json", "selection_summary.json"],
    "results": [
        "hyperparameter_search.csv", "model_comparison_validation.csv",
        "model_comparison_test.csv", "per_species_f1_test.csv",
        "top_confusions_compact_bird_cnn_test.csv",
    ],
}
COMPARISON_SUBDIRECTORIES = ("classification_reports", "confusion_matrices")
EXPECTED_TECHNIQUES = {"logistic_regression", "linear_svm", "compact_bird_cnn"}


def copy_files(
    source_dir: Path,
    destination_dir: Path,
    filenames: list[str],
    *,
    copied: list[Path],
    missing: list[Path],
) -> None:
    destination_dir.mkdir(parents=True, exist_ok=True)
    for filename in filenames:
        source = source_dir / filename
        if not source.is_file():
            missing.append(source)
            continue
        destination = destination_dir / filename
        shutil.copy2(source, destination)
        copied.append(destination)


def validate_comparison_config(path: Path) -> None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Não foi possível ler a configuração da comparação: {path}") from exc

    frozen = payload.get("frozen_models", {})
    selected = payload.get("selected_overall", {})
    missing = EXPECTED_TECHNIQUES.difference(frozen)
    if missing:
        raise ValueError(
            "comparison_config.json não contém os três modelos esperados: "
            + ", ".join(sorted(missing))
        )
    if selected.get("technique_id") not in EXPECTED_TECHNIQUES:
        raise ValueError("comparison_config.json não identifica uma técnica vencedora válida.")


def copy_comparison_experiment(
    comparison_dir: Path,
    project_root: Path,
    *,
    copied: list[Path],
    missing: list[Path],
) -> None:
    metadata_source = comparison_dir / "metadata"
    presentation_root = project_root / "artifacts" / "presentation"
    config_path = metadata_source / "comparison_config.json"
    if not config_path.is_file():
        raise FileNotFoundError(
            "O diretório de comparação não contém metadata/comparison_config.json: "
            f"{comparison_dir}"
        )
    validate_comparison_config(config_path)

    for category, filenames in COMPARISON_FILES_TO_COPY.items():
        copy_files(
            comparison_dir / category,
            presentation_root / category,
            filenames,
            copied=copied,
            missing=missing,
        )

    for subdirectory in COMPARISON_SUBDIRECTORIES:
        source = comparison_dir / "results" / subdirectory
        destination = presentation_root / "results" / subdirectory
        if source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
            copied.extend(path for path in destination.rglob("*") if path.is_file())
        else:
            missing.append(source)

    absent_required = [
        comparison_dir / category / filename
        for category, filenames in COMPARISON_REQUIRED.items()
        for filename in filenames
        if not (comparison_dir / category / filename).is_file()
    ]
    if absent_required:
        details = "\n".join(f"- {path}" for path in absent_required)
        raise FileNotFoundError(
            "A execução de comparação está incompleta. Arquivos obrigatórios ausentes:\n"
            + details
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Copia os artefatos da execução original e, opcionalmente, da comparação "
            "de três técnicas para o site Streamlit."
        )
    )
    parser.add_argument(
        "run_dir", type=Path,
        help="Pasta da execução original .../experiments/compact_bird_cnn_20_species.",
    )
    parser.add_argument(
        "--comparison-dir", type=Path,
        help="Pasta .../experiments/comparison_3_models_20_species.",
    )
    parser.add_argument(
        "--project-root", type=Path,
        default=Path(__file__).resolve().parents[2],
        help="Pasta raiz do repositório Streamlit.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    project_root = args.project_root.expanduser().resolve()
    if not run_dir.is_dir():
        parser.error(f"Diretório da execução original não encontrado: {run_dir}")

    copied: list[Path] = []
    missing: list[Path] = []

    # Mantém a integração com a execução original da CNN.
    for category, filenames in BASE_FILES_TO_COPY.items():
        copy_files(
            run_dir / category,
            project_root / "artifacts" / "presentation" / category,
            filenames,
            copied=copied,
            missing=missing,
        )

    if args.comparison_dir is not None:
        comparison_dir = args.comparison_dir.expanduser().resolve()
        if not comparison_dir.is_dir():
            parser.error(f"Diretório da comparação não encontrado: {comparison_dir}")
        copy_comparison_experiment(
            comparison_dir, project_root, copied=copied, missing=missing
        )

    print(f"Arquivos copiados: {len(set(copied))}")
    for path in sorted(set(copied)):
        print(f"- {path}")
    if missing:
        print("\nArquivos opcionais ausentes:")
        for path in sorted(set(missing)):
            print(f"- {path}")
    if args.comparison_dir is None:
        print(
            "\nAtenção: somente os artefatos da execução original foram copiados. "
            "Para habilitar a comparação de três técnicas, informe --comparison-dir."
        )


if __name__ == "__main__":
    main()
