"""Auditoria da migracao completa dos pilotos P01-P12."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from src.app_experimento.p11_p12 import (
    EMBEDDED_DATA,
    audit_p11_p12_dataset,
    extract_p11_p12_dataset,
)
from src.app_experimento.notebook_migration import (
    MANIFEST_OUTPUT,
    build_migration_manifest,
    export_notebook_code,
)
from src.app_experimento.draft_protocol import PROTOCOL_PATH, read_protocol


ROOT = Path(__file__).resolve().parents[2]
EXTRACTED_DIR = ROOT / "notebooks" / "experimento_ultimo_extracted"


PILOT_MODULES = {
    "P01": "src/app_experimento/model_loader.py",
    "P02_P03": "src/app_experimento/pilot_baseline.py",
    "P04": "src/app_experimento/p04.py",
    "P05_P06": "src/app_experimento/p05_p06.py",
    "P07_P08": "src/app_experimento/p07_p08.py",
    "P09_P10": "src/app_experimento/p09_p10.py",
    "P11_P12": "src/app_experimento/p11_p12.py",
}


def verify_migration() -> dict[str, object]:
    missing_modules = [
        module
        for module in PILOT_MODULES.values()
        if not (ROOT / module).is_file()
    ]
    notebook = ROOT / "notebooks" / "experimento_ultimo.ipynb"
    if not notebook.is_file():
        raise FileNotFoundError(f"Notebook original nao encontrado: {notebook}")

    extracted = export_notebook_code(
        notebook_path=notebook,
        output_dir=EXTRACTED_DIR,
    )
    extracted_count = len(extracted)
    if extracted_count != 58:
        raise RuntimeError(f"Esperadas 58 celulas Python, extraidas {extracted_count}.")
    migration_manifest = build_migration_manifest(notebook, MANIFEST_OUTPUT)
    if migration_manifest["code_cells"] != 58:
        raise RuntimeError("Manifesto da migracao nao contem todas as celulas.")

    with tempfile.TemporaryDirectory() as temporary_dir:
        p11_p12 = extract_p11_p12_dataset(
            EMBEDDED_DATA,
            output_dir=Path(temporary_dir) / "p11_p12",
        )
        audited = audit_p11_p12_dataset(p11_p12["source"])
    p11_count = (len(audited["P11"]["training"]), len(audited["P11"]["validation"]))
    p12_count = (len(audited["P12"]["training"]), len(audited["P12"]["validation"]))
    protocol = read_protocol()
    draft_count = len(protocol)
    draft_swpc = sum(row["tipo"] == "SWPC" for row in protocol)
    draft_swwc = sum(row["tipo"] == "SWWC" for row in protocol)

    return {
        "status": "ok" if not missing_modules else "missing_modules",
        "missing_modules": missing_modules,
        "notebook": str(notebook),
        "extracted_cells": extracted_count,
        "extracted_dir": str(EXTRACTED_DIR),
        "migration_manifest": str(MANIFEST_OUTPUT),
        "pilots": PILOT_MODULES,
        "p11_dataset": p11_count,
        "p12_dataset": p12_count,
        "p11_p12_archive": str(EMBEDDED_DATA),
        "draft_protocol": {
            "path": str(PROTOCOL_PATH),
            "total": draft_count,
            "swpc": draft_swpc,
            "swwc": draft_swwc,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita a migracao P01-P12.")
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify_migration()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
