"""Preparacao e treinamento auditados dos pilotos P05/P06."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from src.app_ia.training.engine import FineTuningConfig, FineTuningEngine, TrainingWeights


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
SOURCE_NAME = "02_treino_experimental_swpc_swwc.jsonl"
SOURCE_SHA = "7b2176ae90248a9749ec037805c370ff17b47c786cef43c6153cef524aff2c93"
P06_EXCLUSIONS = {
    "看见": "B07",
    "吃饭": "B32",
    "读书": "B25",
    "打破": "B26",
    "桌子": "B29/B31",
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl_bytes(data: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]


def locate_p05_p06_source(source: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Fonte P05/P06 nao encontrada: {source}")

    source_bytes: bytes | None = None
    structural_tests: list[dict[str, Any]] | None = None
    candidates = [source] if source.is_file() else [path for path in source.rglob("*") if path.is_file()]

    for candidate in candidates:
        if candidate.name == SOURCE_NAME:
            data = candidate.read_bytes()
            if sha256_bytes(data) == SOURCE_SHA:
                source_bytes = data
        if candidate.name == "03_teste_estrutural_perguntas.jsonl":
            structural_tests = read_jsonl_bytes(candidate.read_bytes())
        if candidate.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(candidate) as archive:
                    for member in archive.namelist():
                        if member.endswith("/" + SOURCE_NAME) or member == SOURCE_NAME:
                            data = archive.read(member)
                            if sha256_bytes(data) == SOURCE_SHA:
                                source_bytes = data
                        if member.endswith("/03_teste_estrutural_perguntas.jsonl"):
                            structural_tests = read_jsonl_bytes(archive.read(member))
            except (OSError, zipfile.BadZipFile):
                continue

    if source_bytes is None:
        raise ValueError(f"Fonte P05/P06 incorreta ou ausente: {SOURCE_NAME}")
    originals = read_jsonl_bytes(source_bytes)
    counts = Counter(row.get("metadata", {}).get("tipo") or "LING" for row in originals)
    if counts != Counter({"LING": 30, "SWPC": 24, "SWWC": 30}):
        raise ValueError(f"Distribuicao P04/P05/P06 inesperada: {dict(counts)}")
    return originals, {
        "source_sha256": sha256_bytes(source_bytes),
        "structural_tests": structural_tests or [],
    }


def build_p05_training(originals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    linguistic = [row for row in originals if "tipo" not in row["metadata"]]
    swpc = [row for row in originals if row["metadata"].get("tipo") == "SWPC"]
    if len(linguistic) != 30 or len(swpc) != 24:
        raise ValueError("P05: esperados 30 exemplos linguísticos e 24 SWPC.")

    system = (
        "Responda em chines simplificado. Se a pergunta exigir SWPC-BNF, "
        "preserve exatamente a sintaxe estrutural. Nao use portugues."
    )

    def add(user: str, assistant: str) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        }

    records: list[dict[str, Any]] = []
    for row in linguistic:
        user = next(message["content"] for message in row["messages"] if message["role"] == "user")
        assistant = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
        records.append(add(user, assistant))

    for row in swpc:
        item = str(row["metadata"]["item"])
        assistant = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
        parts = re.split(r"\s*SWPC-BNF\s*[:：]\s*", assistant, maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"P05: SWPC-BNF ausente no exemplo {item}.")
        explanation = parts[0].strip()
        code = parts[1].strip().rstrip("。").strip()
        if not explanation or "<" not in code or ">" not in code:
            raise ValueError(f"P05: codigo SWPC invalido para {item}.")
        records.extend([
            add(f"Analise brevemente os componentes do caractere chines {item}.", explanation),
            add(
                f"Qual e a estrutura SWPC do caractere chines {item}? Responda em chines e inclua o codigo SWPC-BNF.",
                assistant,
            ),
            add(
                f"Forneca a expressao SWPC-BNF do caractere chines {item}; apresente apenas a expressao.",
                code,
            ),
        ])

    if len(records) != 102:
        raise ValueError(f"P05: esperadas 102 instrucoes, preparadas {len(records)}.")
    return records


def build_p06_training(originals: list[dict[str, Any]]) -> list[dict[str, Any]]:
    linguistic = [row for row in originals if "tipo" not in row["metadata"]]
    swwc = [
        row
        for row in originals
        if row["metadata"].get("tipo") == "SWWC"
        and str(row["metadata"]["item"]) not in P06_EXCLUSIONS
    ]
    if len(linguistic) != 30 or len(swwc) != 25:
        raise ValueError("P06: esperados 30 linguísticos e 25 itens SWWC após exclusões.")

    system = (
        "Responda em chines simplificado. Se a pergunta exigir SWWC-BNF, "
        "preserve exatamente a sintaxe estrutural. Nao use portugues."
    )

    def add(user: str, assistant: str) -> dict[str, Any]:
        return {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ]
        }

    records: list[dict[str, Any]] = []
    for row in linguistic:
        user = next(message["content"] for message in row["messages"] if message["role"] == "user")
        assistant = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
        records.append(add(user, assistant))

    for row in swwc:
        item = str(row["metadata"]["item"])
        assistant = next(message["content"] for message in row["messages"] if message["role"] == "assistant")
        parts = re.split(r"\s*SWWC-BNF\s*[:：]\s*", assistant, maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"P06: SWWC-BNF ausente no exemplo {item}.")
        explanation = parts[0].strip()
        code = parts[1].strip().rstrip("。").strip()
        if not explanation or "<" not in code or ">" not in code:
            raise ValueError(f"P06: codigo SWWC invalido para {item}.")
        records.extend([
            add(f"Analise brevemente a palavra chinesa {item} e explique seu significado em chines.", explanation),
            add(
                f"Qual e a estrutura SWWC da palavra chinesa {item}? Responda em chines e inclua o codigo SWWC-BNF.",
                assistant,
            ),
            add(
                f"Forneca a expressao SWWC-BNF da palavra chinesa {item}; apresente apenas a expressao.",
                code,
            ),
        ])

    if len(records) != 105:
        raise ValueError(f"P06: esperadas 105 instrucoes, preparadas {len(records)}.")
    return records


def train_p05_p06(
    pilot: str,
    source: Path,
    output_root: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    pilot = pilot.upper()
    if pilot not in {"P05", "P06"}:
        raise ValueError("Piloto invalido: use P05 ou P06.")

    originals, audit = locate_p05_p06_source(source)
    training_rows = build_p05_training(originals) if pilot == "P05" else build_p06_training(originals)
    output_root = (output_root or ROOT / "outputs" / "training" / f"{pilot}_06122026").resolve()
    work_dir = output_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = work_dir / f"{pilot}_training_messages.jsonl"
    with dataset_path.open("w", encoding="utf-8") as stream:
        for row in training_rows:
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
        "experiment": pilot,
        "status": "trained",
        "base_model": BASE_MODEL,
        "source_sha256": audit["source_sha256"],
        "training_examples": len(training_rows),
        "training": training,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita e treina P05/P06.")
    parser.add_argument("pilot", choices=("P05", "P06"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only:
        originals, audit = locate_p05_p06_source(args.source)
        rows = build_p05_training(originals) if args.pilot == "P05" else build_p06_training(originals)
        print(args.pilot, len(originals), len(rows), audit["source_sha256"])
        return
    print(json.dumps(train_p05_p06(args.pilot, args.source, args.output, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
