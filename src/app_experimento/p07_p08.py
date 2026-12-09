"""Preparacao auditada e treinamento dos pilotos P07/P08."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from src.app_ia.training.engine import FineTuningConfig, FineTuningEngine, TrainingWeights


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
SOURCE_NAME = "02_treino_experimental_swpc_swwc.jsonl"
PREP_NAME = "prompts_sem_gabarito.jsonl"
SOURCE_SHA = "7b2176ae90248a9749ec037805c370ff17b47c786cef43c6153cef524aff2c93"
PREP_SHA = "2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl_bytes(data: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]


def locate_p07_p08_sources(source: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Fonte P07/P08 nao encontrada: {source}")

    source_bytes: bytes | None = None
    prep_bytes: bytes | None = None

    candidates = [source] if source.is_file() else [path for path in source.rglob("*") if path.is_file()]
    for candidate in candidates:
        if candidate.name == SOURCE_NAME:
            data = candidate.read_bytes()
            if sha256_bytes(data) == SOURCE_SHA:
                source_bytes = data
        if candidate.name.startswith("XS_BNF_v01_preparacao") and candidate.suffix.lower() == ".zip":
            with zipfile.ZipFile(candidate) as archive:
                if PREP_NAME in archive.namelist():
                    data = archive.read(PREP_NAME)
                    if sha256_bytes(data) == PREP_SHA:
                        prep_bytes = data
        if candidate.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(candidate) as archive:
                    for member in archive.namelist():
                        if member.endswith("/" + SOURCE_NAME) or member == SOURCE_NAME:
                            data = archive.read(member)
                            if sha256_bytes(data) == SOURCE_SHA:
                                source_bytes = data
                        if member.endswith("/" + PREP_NAME) or member == PREP_NAME:
                            data = archive.read(member)
                            if sha256_bytes(data) == PREP_SHA:
                                prep_bytes = data
            except (OSError, zipfile.BadZipFile):
                continue

    if source_bytes is None:
        raise ValueError(f"Fonte original incorreta ou ausente: {SOURCE_NAME}")
    if prep_bytes is None:
        raise ValueError(f"Preparacao corrigida incorreta ou ausente: {PREP_NAME}")

    originals = read_jsonl_bytes(source_bytes)
    prompts = read_jsonl_bytes(prep_bytes)
    if len(prompts) != 262:
        raise ValueError("A preparacao corrigida deve conter exatamente 262 prompts.")
    if len({row["item_id"] for row in prompts}) != 262:
        raise ValueError("Os IDs dos prompts corrigidos nao sao exclusivos.")
    if any("gold_draft" in row or "check" in row for row in prompts):
        raise ValueError("Prompts corrigidos nao podem conter gold_draft/check.")
    counts = Counter(row.get("metadata", {}).get("tipo") or "GERAL" for row in originals)
    if counts != {"GERAL": 30, "SWPC": 24, "SWWC": 30}:
        raise ValueError(f"Distribuicao da fonte original inesperada: {dict(counts)}")
    return originals, prompts


def build_p07_training(originals: list[dict[str, Any]], prompts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    reservados = {str(row["item"]) for row in prompts if row["tipo"] == "SWPC"}
    componentes: dict[str, str] = {}
    validos: list[dict[str, str]] = []

    for example in originals:
        if example.get("metadata", {}).get("tipo") != "SWPC":
            continue
        item = str(example["metadata"]["item"])
        response = next(message["content"] for message in example["messages"] if message["role"] == "assistant")
        parts = re.split(r"\s*SWPC-BNF\s*[:：]\s*", response, maxsplit=1)
        if len(parts) != 2:
            continue
        code = parts[1].strip().rstrip("。").strip()
        found = re.search(r"组成：([^。]+)", response)
        pieces = found.group(1).split("+") if found else []
        leaves = re.findall(r"(?<![A-Za-z])[A-Z][a-z](?![A-Za-z])", code)

        if item in reservados or item in {"麦", "磷"} or "EL<" in code or "TMB/" in code:
            continue
        if len(leaves) != len(pieces) or any(len(piece) != 1 for piece in pieces):
            continue
        if any(leaf in componentes and componentes[leaf] != piece for leaf, piece in zip(leaves, pieces)):
            continue
        for leaf, piece in zip(leaves, pieces):
            componentes[leaf] = piece
        converted = re.sub(
            r"(?<![A-Za-z])[A-Z][a-z](?![A-Za-z])",
            lambda match: componentes[match.group()],
            code,
        )
        if re.fullmatch(r"[\u3400-\u9fffLRBT/‡<>,]+", converted):
            validos.append({"item": item, "codigo": converted})

    if len(validos) != 19:
        raise ValueError(f"P07: esperados 19 itens SWPC validos, encontrados {len(validos)}.")

    system = "You analyze Chinese characters using SWPC-BNF. Follow the requested output format exactly. No explanations."
    records: list[dict[str, Any]] = []

    def add(item: str, task: str, user: str, assistant: str) -> None:
        records.append({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "meta": {"item_treino": item, "tarefa": task},
        })

    for example in validos:
        item = example["item"]
        formula = example["codigo"]
        questions = [
            f"Analyze Hanzi {item} using SWPC. Supply one complete assignment and nothing else.",
            f"For this written character ({item}), return its spatial decomposition in SWPC notation.",
            f"请分析汉字「{item}」的字形结构。只输出汉字和SWPC结构式的等式。",
            f"Analise o hanzi {item} e produza somente uma igualdade com sua estrutura SWPC.",
        ]
        for question in questions:
            add(item, "parse", question, f"{item} = {formula}")
        add(item, "decode", f"Which character corresponds to this SWPC structure: {formula}? Answer only with the Hanzi.", item)
        add(item, "valid", f"Judge the structural analysis of Hanzi {item}: {formula}. Return VALID; - if correct.", "VALID; -")
        match = re.fullmatch(r"(LR/|LR‡|TB/|TB‡)<([^<>,]+),([^<>,]+)>", formula)
        if match and match.group(2) != match.group(3):
            wrong = f"{match.group(1)}<{match.group(3)},{match.group(2)}>"
            add(
                item,
                "invalid",
                f"For Hanzi {item}, evaluate this incorrect analysis: {wrong}. Reply INVALID; followed by the corrected SWPC expression.",
                f"INVALID; {formula}",
            )

    for example in originals:
        if example.get("metadata", {}).get("tipo") is None:
            records.append({
                "messages": example["messages"],
                "meta": {"item_treino": "GERAL", "tarefa": "linguistico"},
            })

    if len(records) != 159:
        raise ValueError(f"P07: esperadas 159 instrucoes, preparadas {len(records)}.")
    return records


def build_p08_training(originals: list[dict[str, Any]], prompts: list[dict[str, Any]], seed: int = 42) -> list[dict[str, Any]]:
    reserved = {"看见", "吃饭", "读书", "打破", "桌子", "老师"}
    test_words = {str(row["item"]) for row in prompts if row["tipo"] == "SWWC"}
    operators = {"CO/", "VO/", "RC/", "SUF/"}
    base: list[dict[str, str]] = []
    for example in originals:
        if example.get("metadata", {}).get("tipo") != "SWWC":
            continue
        item = str(example["metadata"]["item"])
        response = next(message["content"] for message in example["messages"] if message["role"] == "assistant")
        parts = re.split(r"\s*SWWC-BNF\s*[:：]\s*", response, maxsplit=1)
        if len(parts) != 2:
            continue
        code = parts[1].strip().rstrip("。").strip()
        match_operator = re.match(r"^([A-Z][A-Z-]*/)<", code)
        operator = match_operator.group(1) if match_operator else "(indefinido)"
        if item in reserved or item in test_words or operator not in operators:
            continue
        match = re.fullmatch(r"([A-Z][A-Z-]*/)<([\u3400-\u9fff]),([\u3400-\u9fff])>", code)
        if match:
            base.append({
                "item": item,
                "codigo": code,
                "operador": match.group(1),
                "esquerda": match.group(2),
                "direita": match.group(3),
            })

    if len(base) != 14:
        raise ValueError(f"P08: esperados 14 itens SWWC, encontrados {len(base)}.")
    system = "Analyze Chinese words using the provided SWWC-BNF operator taxonomy. Follow exactly the requested format, without explanations."
    rows: list[dict[str, Any]] = []

    def add(item: str, task: str, user: str, assistant: str) -> None:
        rows.append({
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "metadata": {"tipo": "SWWC", "item_treino": item, "tarefa": task},
        })

    for example in base:
        item = example["item"]
        code = example["codigo"]
        questions = [
            f"Analyze the structure of the Chinese word {item} in SWWC-BNF. Reply as word = formula.",
            f"What SWWC-BNF formula describes the word {item}? Give only a complete assignment.",
            f"请分析汉语词语「{item}」的SWWC-BNF结构。只输出“词语 = 表达式”。",
            f"Escreva a estrutura SWWC-BNF da palavra chinesa {item}. Responda somente palavra = expressão.",
        ]
        for question in questions:
            add(item, "parse", question, f"{item} = {code}")
        add(item, "decode", f"Decode the SWWC-BNF formula {code}. Reply with the Chinese word only.", item)
        validity = "Is this SWWC-BNF analysis correct for the given word? Reply VALID; - or INVALID; corrected-formula. "
        add(item, "valid", validity + f"Word: {item}. Analysis: {code}", "VALID; -")
        wrong = f"{example['operador']}<{example['direita']},{example['esquerda']}>"
        add(item, "invalid", validity + f"Word: {item}. Analysis: {wrong}", f"INVALID; {code}")

    rng = random.Random(seed)
    same = [(a, b) for i, a in enumerate(base) for b in base[i + 1:] if a["operador"] == b["operador"]]
    different = [(a, b) for i, a in enumerate(base) for b in base[i + 1:] if a["operador"] != b["operador"]]
    for equal, pairs in ((True, same), (False, different)):
        if len(pairs) < 8:
            raise ValueError("P08: nao ha pares suficientes para o conjunto comparativo.")
        for a, b in rng.sample(pairs, 8):
            add(
                f"{a['item']}|{b['item']}",
                "comparar",
                f"Give SWWC-BNF analyses for {a['item']} and {b['item']}. Do their top-level operators match? Reply: formula1; formula2; YES/NO.",
                f"{a['codigo']}; {b['codigo']}; {'YES' if equal else 'NO'}",
            )

    for example in originals:
        if example.get("metadata", {}).get("tipo") is None:
            rows.append({
                "messages": example["messages"],
                "metadata": {"tipo": "GERAL", "item_treino": "GERAL", "tarefa": "linguistico"},
            })

    if len(rows) != 144:
        raise ValueError(f"P08: esperadas 144 instrucoes, preparadas {len(rows)}.")
    return rows


def train_p07_p08(
    pilot: str,
    source: Path,
    output_root: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    pilot = pilot.upper()
    if pilot not in {"P07", "P08"}:
        raise ValueError("Piloto invalido: use P07 ou P08.")
    originals, prompts = locate_p07_p08_sources(source)
    training_rows = build_p07_training(originals, prompts) if pilot == "P07" else build_p08_training(originals, prompts, seed)
    output_root = (output_root or ROOT / "outputs" / "training" / f"{pilot}_06122026").resolve()
    work_dir = output_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = work_dir / f"{pilot}_training_messages.jsonl"
    with dataset_path.open("w", encoding="utf-8") as stream:
        for row in training_rows:
            stream.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")

    config = FineTuningConfig(
        base_model=BASE_MODEL,
        method="qlora",
        epochs=3.0,
        max_length=512,
        seed=seed,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        lr_scheduler_type="constant",
        warmup_steps=0,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        weights=TrainingWeights(
            learning_rate=5e-5,
            batch_size=1,
            gradient_accumulation_steps=8,
            warmup_ratio=0.0,
        ),
    )
    training = FineTuningEngine(config).train(dataset_path, output_root / "adapter_final")
    manifest = {
        "experiment": pilot,
        "status": "trained",
        "base_model": BASE_MODEL,
        "source_sha256": SOURCE_SHA,
        "prep_sha256": PREP_SHA,
        "training_examples": len(training_rows),
        "training": training,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita e treina P07/P08.")
    parser.add_argument("pilot", choices=("P07", "P08"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only:
        originals, prompts = locate_p07_p08_sources(args.source)
        rows = build_p07_training(originals, prompts) if args.pilot == "P07" else build_p08_training(originals, prompts, args.seed)
        print(args.pilot, len(originals), len(prompts), len(rows))
        return
    print(json.dumps(train_p07_p08(args.pilot, args.source, args.output, args.seed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
