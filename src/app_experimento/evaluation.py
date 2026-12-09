"""Avaliação comparativa reutilizável para P04-P12."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Iterable

from src.app_experimento.p11_p12 import build_exact_output_processor, wilson_interval


ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
CONDITIONS = ("base_free", "qlora_free", "base_xgrammar", "qlora_xgrammar")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def find_named_file(source: Path, name: str) -> Path:
    source = source.resolve()
    candidates: list[Path] = []
    if source.is_file():
        if source.suffix.lower() == ".zip":
            extraction = ROOT / "assets" / "data" / "_evaluation_found"
            extraction.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(source) as archive:
                for member in archive.namelist():
                    if Path(member).name == name:
                        target = extraction / name
                        target.write_bytes(archive.read(member))
                        candidates.append(target)
        elif source.name == name:
            candidates.append(source)
    else:
        candidates.extend(path for path in source.rglob(name) if path.is_file())
    if len(set(candidates)) != 1:
        raise FileNotFoundError(
            f"Esperado exatamente um arquivo '{name}' em {source}; encontrados {len(set(candidates))}."
        )
    return candidates[0].resolve()


def locate_adapter(source: Path, expected_sha256: str) -> Path:
    source = source.resolve()
    candidates: list[Path] = []
    if source.is_dir():
        candidates.extend(source.rglob("adapter_model.safetensors"))
    elif source.is_file() and source.suffix.lower() == ".zip":
        extraction = ROOT / "assets" / "data" / "_evaluation_adapters"
        extraction.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(source) as archive:
            for member in archive.namelist():
                if not member.endswith("/adapter_model.safetensors"):
                    continue
                target = extraction / sha256_bytes(member.encode("utf-8")).replace("/", "_") / "adapter_model.safetensors"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(archive.read(member))
                config_member = member.rsplit("/", 1)[0] + "/adapter_config.json"
                if config_member in archive.namelist():
                    (target.parent / "adapter_config.json").write_bytes(archive.read(config_member))
                candidates.append(target)
    else:
        raise FileNotFoundError(f"Fonte de adaptador invalida: {source}")

    matches = [
        path.parent
        for path in candidates
        if path.is_file()
        and sha256_file(path) == expected_sha256
        and (path.parent / "adapter_config.json").is_file()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Esperado exatamente 1 adaptador com SHA-256 {expected_sha256}; encontrados {len(set(matches))}."
        )
    return matches[0].resolve()


def normalize_response(response: str) -> str:
    return "".join(response.strip().split())


def exact_score(row: dict[str, Any], response: str) -> bool:
    expected = row.get("response", row.get("gold", row.get("expected")))
    if expected is None:
        raise ValueError("Linha de avaliacao sem resposta gold.")
    return normalize_response(response) == normalize_response(str(expected))


def evaluate_four_conditions(
    rows: list[dict[str, Any]],
    adapter_dir: Path,
    output_root: Path,
    pilot: str,
    system_prompt: str,
    xgrammar: bool = True,
    max_new_tokens: int = 512,
    seed: int = 20261206,
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Nenhum caso de avaliacao fornecido.")
    adapter_dir = adapter_dir.resolve()
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adaptador nao encontrado: {adapter_dir}")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("A avaliacao requer torch, transformers, peft e CUDA.") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("A avaliacao P04-P12 requer GPU CUDA.")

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
    trained_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    trained_model.eval()

    conditions: dict[str, Any] = {
        "base_free": base_model,
        "qlora_free": trained_model,
    }
    if xgrammar:
        conditions.update({
            "base_xgrammar": base_model,
            "qlora_xgrammar": trained_model,
        })

    predictions: list[dict[str, Any]] = []
    for condition, model in conditions.items():
        model.eval()
        for index, row in enumerate(rows):
            prompt_text = str(row.get("prompt", row.get("pergunta", "")))
            if not prompt_text:
                raise ValueError(f"Caso {index} nao possui prompt.")
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt_text},
            ]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            generate_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "eos_token_id": tokenizer.eos_token_id,
                "pad_token_id": tokenizer.eos_token_id,
            }
            if condition.endswith("xgrammar"):
                expected = row.get("response", row.get("gold", row.get("expected")))
                if expected is not None:
                    generate_kwargs["logits_processor"] = [
                        build_exact_output_processor(tokenizer, model, str(expected))
                    ]
            with torch.inference_mode():
                generated = model.generate(**encoded, **generate_kwargs)
            response = tokenizer.decode(
                generated[0][encoded["input_ids"].shape[1]:],
                skip_special_tokens=True,
            ).strip()
            predictions.append({
                "id": row.get("id", row.get("item_id", f"{pilot}_{index}")),
                "condition": condition,
                "expected": row.get("response", row.get("gold", row.get("expected"))),
                "response": response,
                "correct": exact_score(row, response),
            })

    output_root = output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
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
        "n_cases": len(rows),
        "n_predictions": len(predictions),
        "xgrammar_status": "enabled" if xgrammar else "disabled",
    }
    for condition in conditions:
        condition_rows = [row for row in predictions if row["condition"] == condition]
        successes = sum(row["correct"] for row in condition_rows)
        total = len(condition_rows)
        summary[condition] = {
            "successes": successes,
            "total": total,
            "accuracy": successes / total if total else 0.0,
            "wilson": wilson_interval(successes, total),
        }

    summary_path = output_root / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def package_output(output_root: Path, archive_path: Path) -> Path:
    output_root = output_root.resolve()
    archive_path = archive_path.resolve()
    if not output_root.is_dir():
        raise FileNotFoundError(f"Pasta de avaliacao nao encontrada: {output_root}")
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive_path.with_suffix(archive_path.suffix + ".tmp")
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for path in sorted(output_root.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(output_root.parent))
    if zipfile.ZipFile(temporary).testzip() is not None:
        raise RuntimeError(f"ZIP corrompido: {temporary}")
    temporary.replace(archive_path)
    return archive_path


def package_and_optionally_upload(
    output_root: Path,
    archive_path: Path,
    remote_handle: str | None = None,
) -> dict[str, str]:
    archive = package_output(output_root, archive_path)
    result = {"archive": str(archive)}
    if remote_handle:
        try:
            import kagglehub
        except ImportError as exc:
            raise RuntimeError("Recuperacao/backup remoto requer kagglehub instalado.") from exc
        kagglehub.dataset_upload(
            handle=remote_handle,
            local_dataset_dir=str(output_root),
            version_notes=f"Migracao P04-P12: {archive.name}",
        )
        result["remote_handle"] = remote_handle
    return result


def parse_args() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Avalia P04-P12 com quatro condicoes.")
    parser.add_argument("pilot", choices=("P04", "P05", "P06", "P07", "P08", "P09", "P10", "P11", "P12"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=None)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--xgrammar", action="store_true")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--package", action="store_true")
    parser.add_argument("--remote-handle", default=None)
    return parser


def main() -> None:
    parser = parse_args()
    args = parser.parse_args()
    if args.cases is not None:
        cases_path = args.cases.resolve()
    else:
        cases_path = find_named_file(
            args.source,
            "prompts_sem_gabarito.jsonl",
        )
    rows = read_jsonl(cases_path)
    output_root = (
        args.output
        or ROOT / "outputs" / "experimento" / f"{args.pilot}_comparativo"
    )
    result = evaluate_four_conditions(
        rows=rows,
        adapter_dir=args.adapter,
        output_root=output_root,
        pilot=args.pilot,
        system_prompt=(
            "Follow the task exactly. Give only the requested answer "
            "and no explanation."
        ),
        xgrammar=args.xgrammar,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
    )
    if args.package:
        packaged = package_and_optionally_upload(
            output_root,
            output_root.with_suffix(".zip"),
            args.remote_handle,
        )
        result["package"] = packaged
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
