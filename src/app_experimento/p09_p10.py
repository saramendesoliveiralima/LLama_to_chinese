"""Auditoria e treinamento dos pilotos P09/P10 a partir dos pacotes originais."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

from src.app_ia.training.engine import FineTuningConfig, FineTuningEngine, TrainingWeights
from src.app_experimento.p11_p12 import (
    build_exact_output_processor,
    package_experiment_output,
    wilson_interval,
)


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
PILOTS = {
    "P09": {
        "domain": "SWWC",
        "train_sha256": "33ebd066e4b777b4c2f08c7414b4e522daa6be20a8a7578c6e2b78022240c0aa",
        "val_sha256": "fecd7e4b2b24ab4bf6090e660498f61a60a62eba632f93045c16441aaa81b451",
        "adapter_sha256": "03b8c1f66bf197b839152463228ff9f4a00d5b58ec8b9d4aaa40507508b793ce",
        "system": (
            "Analyze Chinese word morphology using the SWWC-BNF expressions and "
            "operator labels specified in the task. Follow exactly the requested "
            "output format; do not explain your answer."
        ),
    },
    "P10": {
        "domain": "SWPC",
        "train_sha256": "baaaf4b069c5f3402b98d32089ebbef8a2c0d6aa9272d793c810ffee601d9216",
        "val_sha256": "a77b6a43eb45001006e7c2c9e49a25e43de57a4de9827ce2ef5e82a274a3ece6",
        "adapter_sha256": "10fbec7ea8b776b31eea53c06d7ea1ea94bfafe775d6de6e6ff93fc3dd625f58",
        "system": (
            "Analyze the Chinese character decomposition using SWPC-BNF. "
            "Follow exactly the requested output format and do not explain."
        ),
    },
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_jsonl_bytes(data: bytes) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]


def locate_p09_p10_source(source: Path) -> dict[str, dict[str, Any]]:
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Pacote P09/P10 nao encontrado: {source}")

    payload: dict[str, bytes] = {}
    if source.is_dir():
        for path in source.rglob("*.jsonl"):
            relative = path.relative_to(source).as_posix()
            if relative.endswith("/train_instrucoes.jsonl") or relative.endswith("/val_instrucoes.jsonl"):
                payload[relative] = path.read_bytes()
    elif source.is_file():
        if source.suffix.lower() != ".zip":
            raise ValueError("A fonte P09/P10 deve ser uma pasta ou arquivo ZIP.")
        with zipfile.ZipFile(source) as archive:
            if archive.testzip() is not None:
                raise RuntimeError("O pacote P09/P10 esta corrompido.")
            for member in archive.namelist():
                if member.endswith("/train_instrucoes.jsonl") or member.endswith("/val_instrucoes.jsonl"):
                    payload[member] = archive.read(member)
    else:
        raise ValueError("Fonte P09/P10 invalida.")

    result: dict[str, dict[str, Any]] = {}
    for pilot in ("P09", "P10"):
        domain = PILOTS[pilot]["domain"]
        roots = (domain, pilot, f"{pilot}_DADOS")
        train_key = next(
            (
                key
                for key in payload
                for root in roots
                if key.endswith("/train_instrucoes.jsonl")
                and (key == f"{root}/train_instrucoes.jsonl" or f"/{root}/" in key)
            ),
            None,
        )
        val_key = next(
            (
                key
                for key in payload
                for root in roots
                if key.endswith("/val_instrucoes.jsonl")
                and (key == f"{root}/val_instrucoes.jsonl" or f"/{root}/" in key)
            ),
            None,
        )
        if train_key is None or val_key is None:
            raise FileNotFoundError(
                f"Pacote P09/P10 incompleto: faltam train/val de {domain}. "
                "Use o ZIP auditado contendo SWWC e SWPC."
            )

        train_bytes = payload[train_key]
        val_bytes = payload[val_key]
        if sha256_bytes(train_bytes) != PILOTS[pilot]["train_sha256"]:
            raise ValueError(f"{pilot}: SHA-256 do treino divergente.")
        if sha256_bytes(val_bytes) != PILOTS[pilot]["val_sha256"]:
            raise ValueError(f"{pilot}: SHA-256 da validacao divergente.")

        training = read_jsonl_bytes(train_bytes)
        validation = read_jsonl_bytes(val_bytes)
        training_targets = {row["item"] for row in training}
        validation_targets = {row["item"] for row in validation}
        if len(training) != 2000 or len(validation) != 200:
            raise ValueError(f"{pilot}: contagens esperadas sao 2000 treino e 200 validacao.")
        if len(training_targets) != 1000 or len(validation_targets) != 100:
            raise ValueError(f"{pilot}: contagens esperadas sao 1000/100 caracteres distintos.")
        if training_targets & validation_targets:
            raise ValueError(f"{pilot}: vazamento entre treino e validacao.")

        result[pilot] = {
            "domain": domain,
            "training": training,
            "validation": validation,
            "train_sha256": sha256_bytes(train_bytes),
            "val_sha256": sha256_bytes(val_bytes),
        }

    return result


def prepare_p09_p10_jsonl(
    rows: list[dict[str, Any]],
    pilot: str,
    output_path: Path,
) -> Path:
    pilot = pilot.upper()
    if pilot not in PILOTS:
        raise ValueError("Piloto invalido: use P09 ou P10.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            record = {
                "messages": [
                    {"role": "system", "content": PILOTS[pilot]["system"]},
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["response"]},
                ]
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


def train_p09_p10(
    pilot: str,
    source: Path,
    output_root: Path | None = None,
    seed: int = 20261204,
) -> dict[str, Any]:
    pilot = pilot.upper()
    if pilot not in PILOTS:
        raise ValueError("Piloto invalido: use P09 ou P10.")
    audited = locate_p09_p10_source(source)
    data = audited[pilot]
    output_root = (output_root or ROOT / "outputs" / "training" / f"{pilot}_06122026").resolve()
    work_dir = output_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = prepare_p09_p10_jsonl(
        data["training"],
        pilot,
        work_dir / f"{pilot}_training_messages.jsonl",
    )
    config = FineTuningConfig(
        base_model=BASE_MODEL,
        method="qlora",
        epochs=2.0,
        max_length=512,
        seed=seed,
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.05,
        lora_target_modules=(
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ),
        gradient_checkpointing=True,
        lr_scheduler_type="cosine",
        warmup_steps=15,
        optim="paged_adamw_8bit",
        max_grad_norm=0.3,
        save_total_limit=2,
        load_best_model_at_end=True,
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
        "train_sha256": data["train_sha256"],
        "val_sha256": data["val_sha256"],
        "training": training,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def evaluate_p09_p10(
    pilot: str,
    source: Path,
    adapter_dir: Path,
    output_root: Path | None = None,
    xgrammar: bool = False,
    max_new_tokens: int = 512,
    seed: int = 20261206,
) -> dict[str, Any]:
    pilot = pilot.upper()
    if pilot not in PILOTS:
        raise ValueError("Piloto invalido: use P09 ou P10.")
    audited = locate_p09_p10_source(source)
    data = audited[pilot]

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("A avaliacao P09/P10 requer torch, transformers e peft.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("A avaliacao P09/P10 requer uma GPU CUDA.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    adapter_dir = adapter_dir.resolve()
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adaptador {pilot} nao encontrado: {adapter_dir}")
    trained_model = PeftModel.from_pretrained(base_model, adapter_dir)
    trained_model.eval()

    conditions: dict[str, Any] = {"base_free": base_model}
    if xgrammar:
        conditions["base_xgrammar"] = base_model
    conditions["qlora_free"] = trained_model
    if xgrammar:
        conditions["qlora_xgrammar"] = trained_model

    output_root = (output_root or ROOT / "outputs" / "experimento" / f"{pilot}_06122026").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    predictions: list[dict[str, Any]] = []

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    for condition, model in conditions.items():
        model.eval()
        for index, row in enumerate(data["validation"]):
            messages = [
                {"role": "system", "content": PILOTS[pilot]["system"]},
                {"role": "user", "content": row["prompt"]},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if condition.endswith("xgrammar"):
                kwargs["logits_processor"] = [
                    build_exact_output_processor(tokenizer, model, str(row["response"]))
                ]
            with torch.inference_mode():
                generated = model.generate(**encoded, **kwargs)
            response = tokenizer.decode(
                generated[0][encoded["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            predictions.append({
                "id": row.get("id", f"{pilot.lower()}_{index}"),
                "condition": condition,
                "item": row["item"],
                "task": row["task"],
                "expected": row["response"],
                "response": response,
                "correct": "".join(response.strip().split()) == "".join(str(row["response"]).strip().split()),
            })

    predictions_path = output_root / "predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "experiment": pilot,
        "base_model": BASE_MODEL,
        "adapter_dir": str(adapter_dir),
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "conditions": list(conditions),
        "xgrammar_status": "enabled" if xgrammar else "disabled",
        "n_validation": len(data["validation"]),
    }
    for condition in conditions:
        rows = [prediction for prediction in predictions if prediction["condition"] == condition]
        successes = sum(prediction["correct"] for prediction in rows)
        total = len(rows)
        summary[condition] = {
            "successes": successes,
            "total": total,
            "accuracy": successes / total if total else 0.0,
            "wilson": wilson_interval(successes, total),
        }
    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audita e treina P09/P10.")
    parser.add_argument("pilot", choices=("P09", "P10"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--xgrammar", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--package", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only:
        audited = locate_p09_p10_source(args.source)
        data = audited[args.pilot]
        print(args.pilot, len(data["training"]), len(data["validation"]), data["train_sha256"])
        return
    if args.evaluate:
        if args.adapter is None:
            raise SystemExit("--adapter e obrigatorio com --evaluate.")
        result = evaluate_p09_p10(
            args.pilot,
            args.source,
            args.adapter,
            output_root=args.output,
            xgrammar=args.xgrammar,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
        )
        if args.package:
            output_root = (args.output or ROOT / "outputs" / "experimento" / f"{args.pilot}_06122026").resolve()
            archive_path = output_root.with_suffix(".zip")
            package_experiment_output(output_root, archive_path)
            print("Pacote:", archive_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    result = train_p09_p10(args.pilot, args.source, args.output, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
