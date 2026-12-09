"""Exporta todas as células de código do notebook para módulos auditáveis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "notebooks" / "experimento_ultimo.ipynb"
DEFAULT_OUTPUT = ROOT / "notebooks" / "experimento_ultimo_extracted"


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
    print(f"Células exportadas: {len(exported)}")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
