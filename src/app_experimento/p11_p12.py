"""Dados e configuracao dos experimentos P11/P12 incorporados ao projeto."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.app_ia.training.engine import FineTuningConfig, FineTuningEngine, TrainingWeights


ROOT = Path(__file__).resolve().parents[2]
EMBEDDED_DATA = ROOT / "assets" / "data" / "SWPC_06122026_DADOS_P11_P12.zip"
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
XLSX_SHA = "bdef5a08212bc7e4b30c099eeab6b960e968fd653c2f47622148ee8c0c3522fa"
EMBEDDED_ZIP_SHA = "4bb6adaf28d7d5ee729f3409bed80a6744c6f5160b24f04a9fd6760f34261b06"


@dataclass(frozen=True)
class P11P12Experiment:
    mode: str
    epochs: int
    max_length: int
    system_prompt: str


EXPERIMENTS = {
    "P11": P11P12Experiment(
        mode="P11",
        epochs=2,
        max_length=512,
        system_prompt=(
            "Write Chinese character SWPC-BNF using the official two-letter primitive codes. "
            "Follow exactly the requested output format; do not expand primitive codes into characters. "
            "Do not explain your answer."
        ),
    ),
    "P12": P11P12Experiment(
        mode="P12",
        epochs=3,
        max_length=384,
        system_prompt=(
            "You decode SWPC-BNF structural expressions written with official two-letter component codes. "
            "Reply with exactly one Chinese character. Do not explain."
        ),
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def extract_p11_p12_dataset(
    archive: Path = EMBEDDED_DATA,
    output_dir: Path | None = None,
) -> dict[str, Path]:
    archive = archive.resolve()
    output_dir = (output_dir or ROOT / "assets" / "data" / "p11_p12_06122026").resolve()
    if not archive.is_file():
        raise FileNotFoundError(f"Arquivo de dados P11/P12 nao encontrado: {archive}")
    if sha256_file(archive) != EMBEDDED_ZIP_SHA:
        raise ValueError("O ZIP P11/P12 nao corresponde ao conjunto auditado de 06/12/2026.")

    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        if bundle.testzip() is not None:
            raise RuntimeError("O ZIP P11/P12 esta corrompido.")
        for member in bundle.namelist():
            destination = (output_dir / member).resolve()
            if output_dir not in destination.parents and destination != output_dir:
                raise RuntimeError(f"Caminho inseguro no ZIP P11/P12: {member}")
        bundle.extractall(output_dir)

    return {
        "P11": output_dir / "P11",
        "P12": output_dir / "P12",
        "source": output_dir,
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def audit_p11_p12_dataset(data_root: Path) -> dict[str, dict[str, Any]]:
    data_root = data_root.resolve()
    result: dict[str, dict[str, Any]] = {}

    for mode in ("P11", "P12"):
        mode_dir = data_root / mode
        manifest = json.loads((mode_dir / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("xlsx_sha256") != XLSX_SHA:
            raise ValueError(f"{mode}: planilha nao corresponde a revisao 06/12/2026.")

        training_name = "train_instrucoes.jsonl" if mode == "P11" else "train.jsonl"
        validation_name = "val_instrucoes.jsonl" if mode == "P11" else "val.jsonl"
        training = read_jsonl(mode_dir / training_name)
        validation = read_jsonl(mode_dir / validation_name)

        training_targets = {row["item"] for row in training}
        validation_targets = {row["item"] for row in validation}
        if len(training) != 2000 or len(validation) != 200:
            raise ValueError(f"{mode}: contagens de treino/validacao incorretas.")
        if len(training_targets) != 1000 or len(validation_targets) != 100:
            raise ValueError(f"{mode}: contagens de caracteres distintos incorretas.")
        if training_targets & validation_targets:
            raise ValueError(f"{mode}: vazamento entre treino e validacao.")

        if mode == "P11":
            if {row["task"] for row in training + validation} != {"parse", "decode", "validity"}:
                raise ValueError("P11: tarefas esperadas nao correspondem ao conjunto auditado.")
            corpus_hash = sha256_file(mode_dir / training_name)
            if corpus_hash != manifest["train_sha256"]:
                raise ValueError("P11: SHA-256 do corpus de treino divergente.")
        else:
            if {row["task"] for row in training + validation} != {"inverse_decode"}:
                raise ValueError("P12: todas as instrucoes devem ser inverse_decode.")
            if any(row["response"] != row["item"] or row["expr"] not in row["prompt"] for row in training + validation):
                raise ValueError("P12: prompt, expressao ou resposta gold inconsistente.")
            corpus_hash = sha256_file(mode_dir / training_name)
            if corpus_hash != manifest["train_sha256"]:
                raise ValueError("P12: SHA-256 do corpus de treino divergente.")

        result[mode] = {
            "manifest": manifest,
            "training": training,
            "validation": validation,
            "training_path": mode_dir / training_name,
            "validation_path": mode_dir / validation_name,
            "corpus_sha256": corpus_hash,
        }

    return result


def prepare_finetuning_jsonl(
    rows: list[dict[str, Any]],
    system_prompt: str,
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            record = {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": row["response"]},
                ]
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    return output_path


CONDITIONS = ("base_free", "base_xgrammar", "qlora_free", "qlora_xgrammar")


def wilson_interval(successes: int, total: int, z: float = 1.96) -> dict[str, float]:
    if total <= 0:
        return {"low": 0.0, "high": 0.0}
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return {"low": max(0.0, center - margin), "high": min(1.0, center + margin)}


def exact_mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict[str, int]:
    if len(correct_a) != len(correct_b):
        raise ValueError("Os vetores de acerto precisam ter o mesmo tamanho.")
    discordant_ab = sum(a and not b for a, b in zip(correct_a, correct_b))
    discordant_ba = sum(b and not a for a, b in zip(correct_a, correct_b))
    if discordant_ab == discordant_ba:
        p_value = 1.0
    else:
        smaller = min(discordant_ab, discordant_ba)
        larger = max(discordant_ab, discordant_ba)
        p_value = 2 * sum(
            math.comb(discordant_ab + discordant_ba, k) * (0.5 ** (discordant_ab + discordant_ba))
            for k in range(smaller + 1)
        )
        p_value = min(1.0, p_value)
    return {
        "both_correct": sum(a and b for a, b in zip(correct_a, correct_b)),
        "a_only": discordant_ab,
        "b_only": discordant_ba,
        "both_wrong": sum(not a and not b for a, b in zip(correct_a, correct_b)),
        "_p_value": p_value,
    }


def normalize_response(text: str) -> str:
    return "".join(text.strip().split())


def score_prediction(mode: str, row: dict[str, Any], response: str) -> bool:
    actual = normalize_response(response)
    expected = normalize_response(str(row["response"]))
    if mode == "P12":
        return actual == expected

    task = row["task"]
    if task == "parse":
        return actual == expected
    if task == "decode":
        return actual == expected
    if task == "validity":
        expected_status = expected.split(";", 1)[0].strip().upper()
        actual_status = actual.split(";", 1)[0].strip().upper()
        if expected_status == "VALID":
            return actual_status == "VALID"
        return actual_status == "INVALID"
    return False


def ebnf_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def build_exact_output_processor(tokenizer: Any, model: Any, expected: str) -> Any:
    try:
        import xgrammar as xgr
    except ImportError as exc:
        raise RuntimeError("XGrammar nao esta instalado; execute pip install -r requirements.txt.") from exc

    grammar = f"root ::= {ebnf_literal(expected)}"
    xgr.Grammar.from_ebnf(grammar)
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer,
        vocab_size=model.config.vocab_size,
    )
    compiled = xgr.GrammarCompiler(tokenizer_info).compile_grammar(
        grammar,
        root_rule_name="root",
    )
    return xgr.contrib.hf.LogitsProcessor(compiled)


def evaluate_p11_p12(
    mode: str,
    adapter_dir: Path | None = None,
    archive: Path = EMBEDDED_DATA,
    output_root: Path | None = None,
    max_new_tokens: int = 512,
    seed: int = 20261206,
    xgrammar: bool = False,
) -> dict[str, Any]:
    mode = mode.upper()
    if mode not in EXPERIMENTS:
        raise ValueError("Modo invalido: use P11 ou P12.")

    extracted = extract_p11_p12_dataset(archive)
    audited = audit_p11_p12_dataset(extracted["source"])
    data = audited[mode]
    output_root = (output_root or ROOT / "outputs" / "experimento" / f"{mode}_06122026").resolve()
    predictions_path = output_root / "predictions.jsonl"
    output_root.mkdir(parents=True, exist_ok=True)

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "A avaliacao P11/P12 requer torch, transformers e peft. "
            "Instale as dependencias de requirements.txt."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("A avaliacao P11/P12 requer uma GPU CUDA.")

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    base_model.eval()

    qlora_model = None
    if adapter_dir is not None:
        adapter_dir = adapter_dir.resolve()
        if not adapter_dir.is_dir():
            raise FileNotFoundError(f"Adaptador P{mode[-1]} nao encontrado: {adapter_dir}")
        qlora_model = PeftModel.from_pretrained(base_model, adapter_dir)
        qlora_model.eval()

    condition_models: dict[str, Any] = {
        "base_free": base_model,
    }
    if xgrammar:
        condition_models["base_xgrammar"] = base_model
    if qlora_model is not None:
        condition_models.update({
            "qlora_free": qlora_model,
        })
        if xgrammar:
            condition_models["qlora_xgrammar"] = qlora_model

    predictions: list[dict[str, Any]] = []
    for condition, model in condition_models.items():
        model.eval()
        for index, row in enumerate(data["validation"]):
            messages = [
                {"role": "system", "content": EXPERIMENTS[mode].system_prompt},
                {"role": "user", "content": row["prompt"]},
            ]
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            with torch.inference_mode():
                generate_kwargs: dict[str, Any] = dict(
                    **encoded,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.eos_token_id,
                )
                if condition.endswith("xgrammar"):
                    generate_kwargs["logits_processor"] = [
                        build_exact_output_processor(tokenizer, model, str(row["response"]))
                    ]
                generated = model.generate(**generate_kwargs)
            response = tokenizer.decode(
                generated[0][encoded["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            predictions.append({
                "id": row.get("id", f"{mode.lower()}_{index}"),
                "condition": condition,
                "item": row["item"],
                "task": row["task"],
                "prompt": row["prompt"],
                "expected": row["response"],
                "response": response,
                "correct": score_prediction(mode, row, response),
            })

    with predictions_path.open("w", encoding="utf-8") as stream:
        for prediction in predictions:
            stream.write(json.dumps(prediction, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "experiment": mode,
        "base_model": BASE_MODEL,
        "adapter_dir": str(adapter_dir) if adapter_dir is not None else None,
        "seed": seed,
        "max_new_tokens": max_new_tokens,
        "conditions": list(condition_models),
        "xgrammar_status": "enabled" if xgrammar else "disabled",
        "n_validation": len(data["validation"]),
    }
    for condition in condition_models:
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


def package_experiment_output(output_dir: Path, archive_path: Path) -> Path:
    output_dir = output_dir.resolve()
    archive_path = archive_path.resolve()
    if not output_dir.is_dir():
        raise FileNotFoundError(f"Pasta do experimento nao encontrada: {output_dir}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for path in sorted(output_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(output_dir.parent))
    with zipfile.ZipFile(temporary) as archive:
        if archive.testzip() is not None:
            raise RuntimeError(f"ZIP de backup corrompido: {temporary}")
    temporary.replace(archive_path)
    return archive_path


def train_p11_p12(
    mode: str,
    archive: Path = EMBEDDED_DATA,
    output_root: Path | None = None,
    seed: int = 20261205,
) -> dict[str, Any]:
    mode = mode.upper()
    if mode not in EXPERIMENTS:
        raise ValueError("Modo invalido: use P11 ou P12.")

    experiment = EXPERIMENTS[mode]
    extracted_root = extract_p11_p12_dataset(archive)
    audited = audit_p11_p12_dataset(extracted_root["source"])
    data = audited[mode]

    output_root = (output_root or ROOT / "outputs" / "training" / f"{mode}_06122026").resolve()
    work_dir = output_root / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    training_dataset = prepare_finetuning_jsonl(
        data["training"],
        experiment.system_prompt,
        work_dir / f"{mode}_training_messages.jsonl",
    )
    config = FineTuningConfig(
        base_model=BASE_MODEL,
        method="qlora",
        epochs=float(experiment.epochs),
        max_length=experiment.max_length,
        seed=seed,
        lora_rank=8,
        lora_alpha=16,
        lora_dropout=0.05,
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        gradient_checkpointing=True,
        weights=TrainingWeights(
            learning_rate=5e-5,
            batch_size=1,
            gradient_accumulation_steps=8,
            warmup_ratio=0.03,
        ),
    )
    result = FineTuningEngine(config).train(training_dataset, output_root / "adapter_final")
    manifest = {
        "experiment": f"{mode}_SWPC_06122026",
        "status": "trained",
        "dataset_manifest": data["manifest"],
        "corpus_sha256": data["corpus_sha256"],
        "base_model": BASE_MODEL,
        "training": result,
    }
    manifest_path = output_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treina P11/P12 com o conjunto auditado de 06/12/2026.")
    parser.add_argument("mode", choices=("P11", "P12"), help="Direcao do experimento.")
    parser.add_argument("--archive", type=Path, default=EMBEDDED_DATA)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261205)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--adapter", type=Path, default=None, help="Adaptador PEFT para avaliacao.")
    parser.add_argument("--evaluate", action="store_true", help="Avalia o modelo base e o adaptador.")
    parser.add_argument("--xgrammar", action="store_true", help="Inclui condicoes com XGrammar e saida exata.")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--package", action="store_true", help="Compacta a pasta de resultado apos avaliar.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only:
        extracted = extract_p11_p12_dataset(args.archive)
        result = audit_p11_p12_dataset(extracted["source"])
        for mode, data in result.items():
            print(mode, len(data["training"]), len(data["validation"]), data["corpus_sha256"])
        return
    if args.evaluate:
        result = evaluate_p11_p12(
            args.mode,
            adapter_dir=args.adapter,
            archive=args.archive,
            output_root=args.output,
            max_new_tokens=args.max_new_tokens,
            seed=args.seed,
            xgrammar=args.xgrammar,
        )
        if args.package:
            output_root = (args.output or ROOT / "outputs" / "experimento" / f"{args.mode}_06122026").resolve()
            archive_path = output_root.with_suffix(".zip")
            package_experiment_output(output_root, archive_path)
            print("Pacote:", archive_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    result = train_p11_p12(args.mode, args.archive, args.output, args.seed)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
