"""Preparacao controlada e experimental do Piloto 04."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from src.app_ia.training.engine import FineTuningConfig, FineTuningEngine, TrainingWeights


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
CONTROL_NAME = "01_treino_controle.jsonl"
EXPERIMENTAL_NAME = "02_treino_experimental_swpc_swwc.jsonl"
STRUCTURAL_TEST_NAME = "03_teste_estrutural_perguntas.jsonl"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def read_jsonl_bytes(data: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]


def locate_p04_data(source: Path) -> dict[str, list[dict[str, Any]]]:
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Dados do Piloto 04 nao encontrados: {source}")

    found: dict[str, bytes] = {}
    candidates = [source] if source.is_file() else [path for path in source.rglob("*") if path.is_file()]
    for candidate in candidates:
        if candidate.name in {CONTROL_NAME, EXPERIMENTAL_NAME, STRUCTURAL_TEST_NAME}:
            found[candidate.name] = candidate.read_bytes()
        if candidate.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(candidate) as archive:
                    for member in archive.namelist():
                        name = Path(member).name
                        if name in {CONTROL_NAME, EXPERIMENTAL_NAME, STRUCTURAL_TEST_NAME}:
                            found[name] = archive.read(member)
            except (OSError, zipfile.BadZipFile):
                continue

    missing = {CONTROL_NAME, EXPERIMENTAL_NAME, STRUCTURAL_TEST_NAME} - found.keys()
    if missing:
        raise FileNotFoundError(f"Dados P04 incompletos. Faltam: {sorted(missing)}")

    control = read_jsonl_bytes(found[CONTROL_NAME])
    experimental = read_jsonl_bytes(found[EXPERIMENTAL_NAME])
    structural = read_jsonl_bytes(found[STRUCTURAL_TEST_NAME])
    if len(control) != 84 or len(experimental) != 84:
        raise ValueError("P04: esperado 84 registros em controle e experimental.")
    if len(structural) != 30:
        raise ValueError("P04: esperado 30 perguntas estruturais.")
    if not all(a["messages"][:-1] == b["messages"][:-1] for a, b in zip(control, experimental)):
        raise ValueError("P04: pares controle/experimental nao possuem os mesmos prompts.")

    return {
        "control": control,
        "experimental": experimental,
        "structural": structural,
    }


def convert_p04_messages(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for row in rows:
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError("P04: registro sem conversa valida.")
        converted.append({"messages": messages})
    return converted


def train_p04(
    source: Path,
    variant: str,
    output_root: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    variant = variant.lower()
    if variant not in {"control", "experimental"}:
        raise ValueError("Variacao invalida: use control ou experimental.")

    data = locate_p04_data(source)
    rows = convert_p04_messages(data[variant])
    output_root = (output_root or ROOT / "outputs" / "training" / f"P04_{variant}_06122026").resolve()
    work_dir = output_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = work_dir / f"P04_{variant}.jsonl"
    with dataset_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    config = FineTuningConfig(
        base_model=BASE_MODEL,
        method="qlora",
        epochs=2.0,
        max_length=512,
        seed=seed,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        weights=TrainingWeights(
            learning_rate=1e-4,
            batch_size=1,
            gradient_accumulation_steps=4,
            warmup_ratio=0.03,
        ),
    )
    training = FineTuningEngine(config).train(dataset_path, output_root / "adapter_final")
    manifest = {
        "experiment": "P04",
        "variant": variant,
        "status": "trained",
        "base_model": BASE_MODEL,
        "training_examples": len(rows),
        "training": training,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita e treina o Piloto 04.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--variant", choices=("control", "experimental"), default="experimental")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only:
        data = locate_p04_data(args.source)
        print("P04", len(data["control"]), len(data["experimental"]), len(data["structural"]))
        return
    print(json.dumps(train_p04(args.source, args.variant, args.output, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
