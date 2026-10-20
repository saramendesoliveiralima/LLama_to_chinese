"""Executa 100 frases em cada modelo Ollama publicado pelo treinamento."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.output_directories import OUTPUTS_DIR_NAME, SIMULATIONS_DIR_NAME, TRAINING_MODEL_DIR_NAME

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_ROOT = ROOT / OUTPUTS_DIR_NAME / TRAINING_MODEL_DIR_NAME
DEFAULT_OUTPUT = ROOT / OUTPUTS_DIR_NAME / SIMULATIONS_DIR_NAME
PHRASES_FILE = Path(__file__).with_name("phrases.json")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
MODEL_CATALOG_NAME = "ia_llama_models.txt"


def load_phrases(path: Path = PHRASES_FILE, count: int = 100) -> list[str]:
    phrases = json.loads(path.read_text(encoding="utf-8"))
    if len(phrases) < count:
        raise ValueError(f"O arquivo precisa conter pelo menos {count} frases")
    return phrases[:count]


def discover_models(model_root: Path) -> list[dict[str, str]]:
    catalog_path = model_root / MODEL_CATALOG_NAME
    if catalog_path.exists():
        models: list[dict[str, str]] = []
        for line in catalog_path.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if not name:
                continue

            if name == "FINAL":
                kind = "final"
                modelfile = model_root / "final" / "FINAL" / "Modelfile.FINAL"
            elif re.fullmatch(r"RELEASE_\d+", name):
                kind = "release"
                modelfile = model_root / "releases" / name / f"Modelfile.{name}"
            elif re.fullmatch(r"[A-Za-z0-9_-]+_snapshot", name):
                kind = "snapshot"
                round_name = name.removesuffix("_snapshot")
                modelfile = model_root / "snapshots" / name / f"Modelfile.{round_name}.snapshot"
            else:
                raise ValueError(f"Nome de modelo invalido no catalogo {catalog_path}: {name}")

            if not modelfile.is_file():
                raise FileNotFoundError(f"Modelfile listado no catalogo nao encontrado: {modelfile}")
            models.append({"name": name, "kind": kind, "modelfile": str(modelfile)})
        return models

    models: list[dict[str, str]] = []
    snapshots = model_root / "snapshots"
    for modelfile in sorted(snapshots.glob("*/Modelfile.*.snapshot")):
        models.append({"name": modelfile.parent.name, "kind": "snapshot", "modelfile": str(modelfile)})
    releases = model_root / "releases"
    for modelfile in sorted(releases.glob("RELEASE_*/Modelfile.RELEASE_*")):
        models.append({"name": modelfile.parent.name, "kind": "release", "modelfile": str(modelfile)})
    final = model_root / "final" / "FINAL" / "Modelfile.FINAL"
    if final.exists():
        models.append({"name": "FINAL", "kind": "final", "modelfile": str(final)})
    release = model_root / "release" / "Modelfile.release"
    if release.exists() and not any(releases.glob("RELEASE_*/Modelfile.RELEASE_*")):
        models.append({"name": "release", "kind": "release", "modelfile": str(release)})
    return models


def ollama_tag(name: str, run_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower()
    return f"swpc-sim-{safe}-{run_id}"


def run_ollama(tag: str, phrase: str, timeout: int) -> dict[str, Any]:
    prompt = (
        "Analise a frase chinesa abaixo conforme o conhecimento do modelo. "
        "Responda somente com a analise, sem explicar esta instrucao.\n\n"
        f"Frase: {phrase}"
    )
    started = datetime.now(timezone.utc)
    completed = subprocess.run(
        ["ollama", "run", tag, prompt],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    response = completed.stdout.strip()
    input_characters = set(CHINESE_RE.findall(phrase))
    recognized_characters = input_characters.intersection(response)
    score = len(recognized_characters) / len(input_characters) if input_characters else 0.0
    return {
        "phrase": phrase,
        "response": response,
        "stderr": completed.stderr.strip(),
        "return_code": completed.returncode,
        "started_at": started.isoformat(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "ok": completed.returncode == 0,
        "score": round(score, 4),
        "recognized_characters": sorted(recognized_characters),
    }


def summarize_model(results: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    above = sum(result["score"] >= threshold for result in results)
    below = len(results) - above
    return {
        "analyzed_files": len(results),
        "above_threshold": above,
        "below_threshold": below,
        "average_score": round(sum(result["score"] for result in results) / len(results), 4) if results else 0.0,
        "threshold": threshold,
    }


def format_summary(result: dict[str, Any]) -> str:
    lines = [
        "Resumo da simulacao",
        "modelo | analisados | acima | abaixo | media",
    ]
    for model in result["models"]:
        lines.append(
            f"{model['name']} | {model['analyzed_files']} | "
            f"{model['above_threshold']} | {model['below_threshold']} | "
            f"{model['average_score']:.2%}"
        )
    lines.append(f"Melhor modelo: {result['best_model']}")
    lines.append(f"Limiar: {result['models'][0]['threshold']:.2%}")
    return "\n".join(lines) + "\n"


def print_summary(result: dict[str, Any]) -> None:
    print("\n" + format_summary(result), end="")


def simulate(
    model_root: Path = DEFAULT_MODEL_ROOT,
    output_dir: Path = DEFAULT_OUTPUT,
    phrases_path: Path = PHRASES_FILE,
    count: int = 100,
    timeout: int = 300,
    threshold: float = 0.5,
) -> dict[str, Any]:
    models = discover_models(model_root)
    if not models:
        raise FileNotFoundError(f"Nenhum snapshot/release encontrado em {model_root}")
    phrases = load_phrases(phrases_path, count)
    execution_timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    model_results: list[dict[str, Any]] = []
    detailed_model_results: list[dict[str, Any]] = []

    for model in models:
        tag = ollama_tag(model["name"], run_id)
        created = subprocess.run(
            ["ollama", "create", tag, "-f", model["modelfile"]],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if created.returncode != 0:
            raise RuntimeError(f"Falha ao criar {model['name']}: {created.stderr.strip()}")
        results = [run_ollama(tag, phrase, timeout) for phrase in phrases]
        model_result = {
            **model,
            "ollama_tag": tag,
            "results": results,
            "summary": summarize_model(results, threshold),
        }
        (run_dir / f"{model['name']}.json").write_text(
            json.dumps(model_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        detailed_model_results.append(model_result)
        model_results.append({
            "name": model["name"],
            "kind": model["kind"],
            **model_result["summary"],
        })

    best_model = max(model_results, key=lambda item: item["average_score"])

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "phrase_count": len(phrases),
        "model_count": len(model_results),
        "score_rule": "proporcao de caracteres chineses da frase presentes na resposta",
        "best_model": best_model["name"],
        "models": model_results,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "latest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_text = format_summary(manifest)
    (run_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    (output_dir / "comparison_summary.txt").write_text(summary_text, encoding="utf-8")
    result_file = output_dir / f"{execution_timestamp}.json"
    complete_result = {
        **manifest,
        "execution_timestamp": execution_timestamp,
        "timeout": timeout,
        "threshold": threshold,
        "models": detailed_model_results,
    }
    result_file.write_text(json.dumps(complete_result, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"run_dir": str(run_dir), "result_file": str(result_file), **manifest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara os modelos publicados pelo treinamento via Ollama.")
    parser.add_argument("--training-model-dir", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phrases", type=Path, default=PHRASES_FILE)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Pontuacao minima para classificar uma resposta como acima do limiar (0 a 1).",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold deve estar entre 0 e 1")
    result = simulate(args.training_model_dir, args.output_dir, args.phrases, args.count, args.timeout, args.threshold)
    print_summary(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
