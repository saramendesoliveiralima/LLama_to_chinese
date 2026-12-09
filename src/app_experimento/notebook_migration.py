"""Exporta todas as células de código do notebook para módulos auditáveis."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "experimento_ultimo.ipynb"
DEFAULT_OUTPUT = ROOT / "notebooks" / "experimento_ultimo_extracted"
MANIFEST_OUTPUT = ROOT / "notebooks" / "experimento_ultimo_migration.json"


MIGRATED_CELL_RANGES = {
    "P01": (1, 12),
    "P02_P03": (13, 20),
    "P04": (21, 23),
    "P05_P06": (24, 32),
    "DRAFT_76": (33, 34),
    "P07_P08": (37, 39),
    "P09_P10": (41, 47),
    "P11_P12": (49, 54),
}


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_migration_manifest(
    notebook_path: Path = NOTEBOOK,
    manifest_path: Path = MANIFEST_OUTPUT,
) -> dict[str, object]:
    notebook_path = notebook_path.resolve()
    manifest_path = manifest_path.resolve()
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    entries: list[dict[str, object]] = []

    for index, cell in enumerate(notebook.get("cells", [])):
        source = "".join(cell.get("source", [])).strip()
        if not source:
            continue
        owner = "reference"
        status = "exportado"
        for pilot, (start, end) in MIGRATED_CELL_RANGES.items():
            if start <= index <= end:
                owner = pilot
                status = "migrado" if pilot not in {"P05_P06", "P07_P08", "P09_P10"} else "modularizado_requer_dados"
                break
        entries.append({
            "cell": index,
            "cell_type": cell.get("cell_type"),
            "chars": len(source),
            "sha256": _sha256_text(source),
            "owner": owner,
            "status": status,
            "extracted_file": f"cell_{index:03d}.py",
        })

    manifest = {
        "notebook": str(notebook_path),
        "nbformat": notebook.get("nbformat"),
        "nbformat_minor": notebook.get("nbformat_minor"),
        "code_cells": len(entries),
        "cells": entries,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def export_notebook_code(
    notebook_path: Path = NOTEBOOK,
    output_dir: Path = DEFAULT_OUTPUT,
) -> list[Path]:
    notebook_path = notebook_path.resolve()
    output_dir = output_dir.resolve()
    if not notebook_path.is_file():
        raise FileNotFoundError(f"Notebook nao encontrado: {notebook_path}")

    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []

    for index, cell in enumerate(notebook.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell.get("source", []))
        if not source.strip():
            continue
        target = output_dir / f"cell_{index:03d}.py"
        target.write_text(
            "# Extracted automatically from notebooks/experimento_ultimo.ipynb\n"
            f"# Original cell: {index}\n\n"
            + source,
            encoding="utf-8",
        )
        exported.append(target)

    return exported


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extrai todas as células Python do experimento.")
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exported = export_notebook_code(args.notebook, args.output)
    build_migration_manifest(args.notebook, MANIFEST_OUTPUT)
    print(f"Células exportadas: {len(exported)}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
