"""Baseline e pilotos P02/P03 para o experimento do notebook."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path
from typing import Any

from src.app_ia.training.engine import FineTuningConfig, FineTuningEngine, TrainingWeights


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def locate_pilot_files(source: Path) -> dict[str, Path]:
    source = source.resolve()
    if not source.exists():
        raise FileNotFoundError(f"Fonte Pilotos 02/03 nao encontrada: {source}")

    found: dict[str, Path] = {}
    candidates = [source] if source.is_file() else [path for path in source.rglob("*") if path.is_file()]
    for candidate in candidates:
        if candidate.name in {"piloto02_rev1_pt_zh_treino.jsonl", "piloto03_prompts.jsonl"}:
            found[candidate.name] = candidate
        if candidate.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(candidate) as archive:
                    for member in archive.namelist():
                        name = Path(member).name
                        if name in {"piloto02_rev1_pt_zh_treino.jsonl", "piloto03_prompts.jsonl"}:
                            target = ROOT / "assets" / "data" / "pilotos_02_03" / name
                            target.parent.mkdir(parents=True, exist_ok=True)
                            if not target.exists():
                                target.write_bytes(archive.read(member))
                            found[name] = target
            except (OSError, zipfile.BadZipFile):
                continue

    missing = {"piloto02_rev1_pt_zh_treino.jsonl", "piloto03_prompts.jsonl"} - found.keys()
    if missing:
        raise FileNotFoundError(f"Arquivos Pilotos 02/03 ausentes: {sorted(missing)}")
    return found


def audit_pilot02_p03(source: Path) -> dict[str, Any]:
    files = locate_pilot_files(source)
    training = read_jsonl(files["piloto02_rev1_pt_zh_treino.jsonl"])
    prompts = read_jsonl(files["piloto03_prompts.jsonl"])
    if len(training) != 30:
        raise ValueError(f"Piloto 02: esperados 30 exemplos, encontrados {len(training)}.")
    if len(prompts) != 30:
        raise ValueError(f"Piloto 03: esperadas 30 perguntas, encontradas {len(prompts)}.")
    if len({row["id"] for row in prompts}) != 30:
        raise ValueError("Piloto 03: ids das perguntas nao sao exclusivos.")
    for row in training:
        messages = row.get("messages")
        if not isinstance(messages, list) or len(messages) < 2:
            raise ValueError("Piloto 02: registro sem conversa valida.")
        if not any(message.get("role") == "assistant" for message in messages):
            raise ValueError("Piloto 02: falta resposta do assistente.")
    return {
        "training": training,
        "prompts": prompts,
        "training_path": files["piloto02_rev1_pt_zh_treino.jsonl"],
        "prompt_path": files["piloto03_prompts.jsonl"],
    }


def prepare_pilot02_jsonl(rows: list[dict[str, Any]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps({"messages": row["messages"]}, ensure_ascii=False) + "\n")
    return output_path


def train_pilot02(
    source: Path,
    output_root: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    audited = audit_pilot02_p03(source)
    output_root = (output_root or ROOT / "outputs" / "training" / "Piloto02_06122026").resolve()
    work_dir = output_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = prepare_pilot02_jsonl(
        audited["training"],
        work_dir / "piloto02_training_messages.jsonl",
    )
    config = FineTuningConfig(
        base_model=BASE_MODEL,
        method="qlora",
        epochs=2.0,
        max_length=256,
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
        "experiment": "PILOTO02",
        "status": "trained",
        "base_model": BASE_MODEL,
        "training_examples": len(audited["training"]),
        "prompt_examples": len(audited["prompts"]),
        "training": training,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def evaluate_pilot03(
    source: Path,
    adapter_dir: Path | None,
    output_root: Path | None = None,
    max_new_tokens: int = 96,
) -> dict[str, Any]:
    audited = audit_pilot02_p03(source)
    output_root = (output_root or ROOT / "outputs" / "experimento" / "Piloto03_baseline").resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("A avaliacao P03 requer torch, transformers e peft.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("A avaliacao P03 requer uma GPU CUDA.")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    if adapter_dir is not None:
        adapter_dir = adapter_dir.resolve()
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Adaptador Piloto 02 nao encontrado: {adapter_dir}")
        model = PeftModel.from_pretrained(model, adapter_dir)

    eos_ids = [tokenizer.eos_token_id]
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    if isinstance(eot_id, int) and eot_id >= 0:
        eos_ids.append(eot_id)

    predictions: list[dict[str, Any]] = []
    model.eval()
    for row in audited["prompts"]:
        prompt = tokenizer.apply_chat_template(
            row["messages"],
            tokenize=False,
            add_generation_prompt=True,
        )
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
            return_attention_mask=True,
        ).to(model.device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.eos_token_id,
            )
        response = tokenizer.decode(
            generated[0][encoded["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()
        predictions.append({
            "id": row["id"],
            "categoria": row.get("categoria", ""),
            "pergunta": next(
                (message["content"] for message in row["messages"] if message["role"] == "user"),
                "",
            ),
            "resposta_modelo": response,
            "modelo": BASE_MODEL,
            "experimento": "pos_qlora_piloto02" if adapter_dir is not None else "baseline_corrigido",
            "quantizacao": "NF4_4bits",
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        })

    predictions_path = output_root / (
        "piloto03_pos_qlora.jsonl" if adapter_dir is not None else "piloto03_baseline_corrigido.jsonl"
    )
    with predictions_path.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    comparison_path = output_root / "piloto03_comparacao.json"
    comparison_path.write_text(
        json.dumps(
            {
                "experiment": "PILOTO03",
                "base_model": BASE_MODEL,
                "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
                "n_questions": len(predictions),
                "predictions": predictions,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    csv_path = output_root / "piloto03_comparacao.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["ID", "Categoria", "Pergunta", "Resposta"])
        for prediction in predictions:
            writer.writerow([
                prediction["id"],
                prediction["categoria"],
                prediction["pergunta"],
                prediction["resposta_modelo"],
            ])

    return {
        "experiment": "PILOTO03",
        "n_questions": len(predictions),
        "predictions_path": str(predictions_path),
        "comparison_json": str(comparison_path),
        "comparison_csv": str(csv_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pilotos 02/03: treino QLoRA e avaliação baseline.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--action", choices=("audit", "train", "evaluate"), default="audit")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.action == "audit":
        audited = audit_pilot02_p03(args.source)
        print("PILOTO02", len(audited["training"]))
        print("PILOTO03", len(audited["prompts"]))
        return
    if args.action == "train":
        print(json.dumps(train_pilot02(args.source, args.output, args.seed), ensure_ascii=False, indent=2))
        return
    print(json.dumps(
        evaluate_pilot03(args.source, args.adapter, args.output, args.max_new_tokens),
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
