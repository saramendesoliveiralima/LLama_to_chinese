"""Avalia snapshots/releases treinados via PEFT ou modelos publicados no Ollama."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import requests
from collections import Counter
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any

from src.output_directories import (
    EXPERIMENTO_DIR_NAME,
    FINAL_TEST_DIR_NAME,
    OUTPUTS_DIR_NAME,
    PROFESSOR_TEST_DIR_NAME,
    TRAINING_MODEL_DIR_NAME,
)

ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL_OLLAMA = "llama3:9b"
BASE_MODEL_NAME = "BASELINE_LLAMA3_9B"
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL_ROOT = ROOT / OUTPUTS_DIR_NAME / TRAINING_MODEL_DIR_NAME
DEFAULT_FINAL_TEST_PDF = ROOT / "assets" / "test" / "Chinese_test_22082026_v03.pdf"
DEFAULT_FINAL_TEST_OUTPUT = ROOT / OUTPUTS_DIR_NAME / FINAL_TEST_DIR_NAME
DEFAULT_PROFESSOR_PROMPT = ROOT / "assets" / "prompt" / "prompt_professor_swpc_swwc.txt"
DEFAULT_PROFESSOR_TEST_OUTPUT = ROOT / OUTPUTS_DIR_NAME / PROFESSOR_TEST_DIR_NAME
DEFAULT_EXPERIMENTO_DIR = ROOT / OUTPUTS_DIR_NAME / EXPERIMENTO_DIR_NAME
DEFAULT_OUTPUT = DEFAULT_EXPERIMENTO_DIR / "legacy"
DEFAULT_PHRASE_DIR = DEFAULT_EXPERIMENTO_DIR / "frases"
DEFAULT_EXPECTED_DIR = DEFAULT_EXPERIMENTO_DIR / "esperada"
DEFAULT_OBTAINED_DIR = DEFAULT_EXPERIMENTO_DIR / "obtida"
DEFAULT_COMPARISON_DIR = DEFAULT_EXPERIMENTO_DIR / "comparada"
PHRASES_FILE = Path(__file__).with_name("phrases.json")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
MODEL_CATALOG_NAME = "ia_llama_models.txt"
EXPERIMENTO_SNAPSHOT_ROUNDS = frozenset({"dt1", "dt2", "dt3"})



def _resolve_trained_model(model_root: Path, manifest_path: Path) -> dict[str, str] | None:
    if not manifest_path.is_file():
        return None

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    trained_model = manifest.get("trained_model")
    if trained_model is None:
        training = manifest.get("training", {})
        if training.get("status") != "trained" or training.get("artifact_type") != "peft_adapter":
            return None
        config = training.get("config", {})
        trained_model = {
            "adapter_dir": training.get("output_dir"),
            "base_model": config.get("base_model"),
            "method": training.get("method"),
            "precision": training.get("precision"),
        }

    required = ("adapter_dir", "base_model", "method", "precision")
    if not isinstance(trained_model, dict) or any(not trained_model.get(key) for key in required):
        raise ValueError(f"Metadados do adaptador incompletos em {manifest_path}")

    adapter_dir = Path(trained_model["adapter_dir"])
    if not adapter_dir.is_absolute():
        candidates = (Path.cwd() / adapter_dir, model_root / adapter_dir, manifest_path.parent / adapter_dir)
        adapter_dir = next((candidate for candidate in candidates if candidate.is_dir()), candidates[0])
    adapter_dir = adapter_dir.resolve()
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Configuração do adaptador PEFT não encontrada: {adapter_dir / 'adapter_config.json'}")
    if not any((adapter_dir / filename).is_file() for filename in ("adapter_model.safetensors", "adapter_model.bin")):
        raise FileNotFoundError(f"Pesos do adaptador PEFT não encontrados em {adapter_dir}")

    return {
        "adapter_dir": str(adapter_dir),
        "base_model": str(trained_model["base_model"]),
        "method": str(trained_model["method"]),
        "precision": str(trained_model["precision"]),
    }


def _resolve_ollama_model_tag(manifest_path: Path) -> str | None:
    if not manifest_path.is_file():
        return None
    model_tag = json.loads(manifest_path.read_text(encoding="utf-8")).get("ollama_model")
    if model_tag is not None and (not isinstance(model_tag, str) or not model_tag.strip()):
        raise ValueError(f"Tag Ollama inválida em {manifest_path}")
    return model_tag


def load_phrases(path: Path = PHRASES_FILE, count: int = 100) -> list[str]:
    phrases = json.loads(path.read_text(encoding="utf-8"))
    if len(phrases) < count:
        raise ValueError(f"O arquivo precisa conter pelo menos {count} frases")
    return phrases[:count]


def _phrase_from_file(path: Path) -> str:
    if path.suffix.lower() == ".txt":
        phrase = path.read_text(encoding="utf-8").strip()
    else:
        content = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(content, str):
            phrase = content.strip()
        elif isinstance(content, dict):
            phrase = next(
                (
                    str(content[key]).strip()
                    for key in ("frase", "phrase", "text", "input")
                    if isinstance(content.get(key), str) and content[key].strip()
                ),
                "",
            )
        else:
            phrase = ""
    if not phrase:
        raise ValueError(f"Nenhuma frase encontrada em {path}")
    return phrase


def load_phrase_cases(phrase_dir: Path, expected_dir: Path) -> list[dict[str, Any]]:
    """Carrega frases individuais e suas referências JSON pelo nome ou pelo texto."""
    if not phrase_dir.is_dir():
        raise FileNotFoundError(f"Pasta de frases não encontrada: {phrase_dir}")
    if not expected_dir.is_dir():
        raise FileNotFoundError(f"Pasta de referências esperadas não encontrada: {expected_dir}")

    expected_by_stem: dict[str, tuple[Path, dict[str, Any]]] = {}
    expected_by_phrase: dict[str, tuple[Path, dict[str, Any]]] = {}
    for path in sorted(expected_dir.glob("*.json")):
        if path.name.lower() == "index.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"A referência precisa ser um objeto JSON: {path}")
        phrase = next(
            (
                str(payload[key]).strip()
                for key in ("frase", "phrase", "text", "input")
                if isinstance(payload.get(key), str) and payload[key].strip()
            ),
            "",
        )
        if not phrase:
            raise ValueError(f"A referência não contém a frase: {path}")
        expected_by_stem[path.stem] = (path, payload)
        expected_by_phrase.setdefault(phrase, (path, payload))

    phrase_files = sorted(
        path for path in phrase_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".txt", ".json"} and path.name.lower() != "index.json"
    )
    if not phrase_files:
        raise ValueError(f"Nenhum arquivo .txt ou .json de frase encontrado em {phrase_dir}")

    cases = []
    output_ids: set[str] = set()
    for path in phrase_files:
        phrase = _phrase_from_file(path)
        expected_entry = expected_by_stem.get(path.stem) or expected_by_phrase.get(phrase)
        if expected_entry is None:
            raise FileNotFoundError(f"Referência esperada para '{phrase}' não encontrada em {expected_dir}")
        expected_path, expected_payload = expected_entry
        expected_phrase = next(
            (
                expected_payload[key].strip()
                for key in ("frase", "phrase", "text", "input")
                if isinstance(expected_payload.get(key), str) and expected_payload[key].strip()
            ),
            "",
        )
        if expected_phrase != phrase:
            raise ValueError(f"A frase em {path} não corresponde à referência {expected_path}")
        output_id = _safe_output_name(path.stem)
        if output_id in output_ids:
            raise ValueError(f"IDs de frase repetidos após normalização do nome do arquivo: {output_id}")
        output_ids.add(output_id)
        cases.append({
            "id": path.stem,
            "phrase": phrase,
            "phrase_path": path,
            "expected_path": expected_path,
            "expected": expected_payload,
        })
    return cases


def _normalize_reference_node(node: dict[str, Any]) -> dict[str, Any]:
    char = node.get("char")
    components = node.get("swpc_components", [])
    children = node.get("children", [])
    if not isinstance(char, str) or not char:
        raise ValueError("A árvore esperada contém um caractere inválido.")
    if not isinstance(components, list) or any(not isinstance(item, str) or not item for item in components):
        raise ValueError(f"Componentes SWPC inválidos para '{char}'.")
    if not isinstance(children, list) or any(not isinstance(item, dict) for item in children):
        raise ValueError(f"Subárvore inválida para '{char}'.")
    return {
        "char": char,
        "components": components,
        "children": [_normalize_reference_node(child) for child in children],
    }


def _reference_token_trees(payload: dict[str, Any]) -> list[dict[str, Any]]:
    decoded = payload.get("decodificacao", payload.get("decoded"))
    if not isinstance(decoded, dict):
        raise ValueError("A referência esperada não contém 'decodificacao' ou 'decoded'.")
    words = decoded.get("words", decoded.get("word_level", []))
    if not isinstance(words, list):
        raise ValueError("A referência esperada contém uma lista de tokens inválida.")
    expected_tokens = payload.get("tokens")
    if expected_tokens is not None and not isinstance(expected_tokens, list):
        raise ValueError("A lista de tokens da referência esperada é inválida.")
    token_trees = []
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get("word"), str):
            raise ValueError("A referência esperada contém um token inválido.")
        characters = word.get("characters", [])
        if not isinstance(characters, list) or not characters or any(not isinstance(char, dict) for char in characters):
            raise ValueError(f"A árvore de caracteres do token '{word['word']}' é inválida.")
        token_trees.append({
            "token": word["word"],
            "characters": [_normalize_reference_node(char) for char in characters],
        })
    tokens = [tree["token"] for tree in token_trees]
    if not tokens:
        raise ValueError("A referência esperada não contém tokens.")
    if isinstance(expected_tokens, list) and expected_tokens != tokens:
        raise ValueError("A lista de tokens diverge dos tokens na decodificação esperada.")
    if not any(_node_components(tree["characters"]) for tree in token_trees):
        raise ValueError("A referência esperada não contém componentes SWPC.")
    return token_trees


def build_phrase_comparison_prompt(phrase: str) -> str:
    return (
        "Analise a segmentacao chinesa e sua arvore de componentes SWPC. Retorne "
        "somente JSON valido, sem Markdown nem explicacoes, neste formato: "
        "{\"tokens\":[{\"token\":\"詞\",\"characters\":[{\"char\":\"詞\","
        "\"components\":[\"部件\"],\"children\":[{\"char\":\"部件\","
        "\"components\":[],\"children\":[]}]}]}]}. "
        "Liste cada token da frase e cada caractere do token na ordem original. "
        "Em cada caractere, informe os componentes SWPC diretos e recursivamente "
        "os filhos em children; folhas devem usar children vazio. Preserve a ordem "
        "dos componentes. Pare se um caractere se repetir no caminho e limite a "
        "profundidade a 16. Nao omita partes conhecidas nem acrescente texto fora "
        "do objeto JSON.\n\n"
        f"Frase: {phrase}"
    )


def _parse_structured_response(response: str) -> tuple[dict[str, Any] | None, str | None]:
    candidate = response.strip()
    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"JSON inválido na resposta: {exc.msg}"
    if not isinstance(payload, dict):
        return None, "A resposta JSON precisa ser um objeto."
    values = payload.get("tokens")
    if not isinstance(values, list) or any(not isinstance(value, dict) for value in values):
        return None, "O campo 'tokens' precisa ser uma lista de objetos com a árvore de cada token."
    try:
        parsed_trees = [_normalize_response_token(value) for value in values]
    except ValueError as exc:
        return None, str(exc)
    if not parsed_trees:
        return None, "A lista 'tokens' não pode estar vazia."
    return {
        "tokens": [tree["token"] for tree in parsed_trees],
        "token_trees": parsed_trees,
    }, None


def _normalize_response_node(node: Any) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise ValueError("A resposta contém um nó de árvore que não é um objeto.")
    char = node.get("char")
    components = node.get("components")
    children = node.get("children")
    if not isinstance(char, str) or not char:
        raise ValueError("Cada nó precisa conter 'char' como texto não vazio.")
    if not isinstance(components, list) or any(not isinstance(item, str) or not item for item in components):
        raise ValueError(f"Os componentes de '{char}' precisam ser textos não vazios.")
    if not isinstance(children, list):
        raise ValueError(f"'children' de '{char}' precisa ser uma lista.")
    return {
        "char": char,
        "components": components,
        "children": [_normalize_response_node(child) for child in children],
    }


def _normalize_response_token(token: dict[str, Any]) -> dict[str, Any]:
    name = token.get("token")
    characters = token.get("characters")
    if not isinstance(name, str) or not name:
        raise ValueError("Cada token precisa conter 'token' como texto não vazio.")
    if not isinstance(characters, list) or any(not isinstance(char, dict) for char in characters):
        raise ValueError(f"'characters' do token '{name}' precisa ser uma lista de objetos.")
    return {
        "token": name,
        "characters": [_normalize_response_node(char) for char in characters],
    }


def _node_components(nodes: list[dict[str, Any]]) -> list[str]:
    components: list[str] = []
    for node in nodes:
        components.extend(node["components"])
        components.extend(_node_components(node["children"]))
    return components


def _tree_signature(node: dict[str, Any]) -> tuple[Any, ...]:
    return (
        node["char"],
        tuple(node["components"]),
        tuple(_tree_signature(child) for child in node["children"]),
    )


def _tree_signatures(token_trees: list[dict[str, Any]]) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    roots: list[tuple[Any, ...]] = []
    all_nodes: list[tuple[Any, ...]] = []

    def collect(node: dict[str, Any]) -> tuple[Any, ...]:
        signature = _tree_signature(node)
        all_nodes.append(signature)
        for child in node["children"]:
            collect(child)
        return signature

    for token in token_trees:
        for character in token["characters"]:
            roots.append(collect(character))
    return roots, all_nodes


def _compare_multisets(expected: list[Any], actual: list[Any]) -> dict[str, Any]:
    expected_counts = Counter(expected)
    actual_counts = Counter(actual)
    matched = expected_counts & actual_counts
    missing = expected_counts - actual_counts
    extra = actual_counts - expected_counts
    true_positive = sum(matched.values())
    false_negative = sum(missing.values())
    false_positive = sum(extra.values())
    expected_count = sum(expected_counts.values())
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / expected_count if expected_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "expected_count": expected_count,
        "correct_count": true_positive,
        "missing_count": false_negative,
        "extra_count": false_positive,
        "error_count": false_negative + false_positive,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact": false_negative == 0 and false_positive == 0,
        "expected": sorted(expected_counts.elements()),
        "matched": sorted(matched.elements()),
        "missing": sorted(missing.elements()),
        "extra": sorted(extra.elements()),
    }


def compare_token_components(
    expected_payload: dict[str, Any],
    actual_response: dict[str, Any],
) -> dict[str, Any]:
    expected_trees = _reference_token_trees(expected_payload)
    actual_trees = actual_response.get("token_trees", [])
    expected_tokens = [tree["token"] for tree in expected_trees]
    actual_tokens = [tree["token"] for tree in actual_trees]
    expected_token_chars = list("".join(expected_tokens))
    actual_token_chars = list("".join(actual_tokens))
    expected_components = [
        component
        for token in expected_trees
        for component in _node_components(token["characters"])
    ]
    actual_components = [
        component
        for token in actual_trees
        for component in _node_components(token["characters"])
    ]
    expected_roots, expected_subtrees = _tree_signatures(expected_trees)
    actual_roots, actual_subtrees = _tree_signatures(actual_trees)
    token_metrics = _compare_multisets(expected_tokens, actual_tokens)
    token_metrics["sequence_exact"] = expected_tokens == actual_tokens
    token_character_metrics = _compare_multisets(expected_token_chars, actual_token_chars)
    component_metrics = _compare_multisets(expected_components, actual_components)
    tree_metrics = _compare_multisets(expected_subtrees, actual_subtrees)
    root_tree_metrics = _compare_multisets(expected_roots, actual_roots)
    root_tree_metrics["sequence_exact"] = expected_roots == actual_roots
    return {
        "tokens": token_metrics,
        "token_characters": token_character_metrics,
        "components": component_metrics,
        "tree_nodes": tree_metrics,
        "tree_roots": root_tree_metrics,
        "exact": token_metrics["sequence_exact"] and root_tree_metrics["sequence_exact"],
        "combined_f1": (
            token_character_metrics["f1"] + component_metrics["f1"] + tree_metrics["f1"]
        ) / 3,
    }


def _safe_output_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._") or "model"


def _write_tsv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_directory_model(
    model: dict[str, Any],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    phrase_count = len(results)
    successful = sum(result["ok"] for result in results)
    aggregate: dict[str, Any] = {
        "name": model["name"],
        "kind": model["kind"],
        "backend": model["backend"],
        "phrase_count": phrase_count,
        "successful_responses": successful,
        "failed_responses": phrase_count - successful,
        "generation_failures": sum(not result["generation_ok"] for result in results),
        "format_failures": sum(not result["format_ok"] for result in results),
        "exact_phrases": sum(result["comparison"]["exact"] for result in results),
        "exact_phrase_rate": sum(result["comparison"]["exact"] for result in results) / phrase_count if phrase_count else 0.0,
        "exact_token_phrases": sum(result["comparison"]["tokens"]["sequence_exact"] for result in results),
        "exact_tree_phrases": sum(result["comparison"]["tree_roots"]["sequence_exact"] for result in results),
    }
    for group in ("tokens", "token_characters", "components", "tree_nodes"):
        expected = sum(result["comparison"][group]["expected_count"] for result in results)
        correct = sum(result["comparison"][group]["correct_count"] for result in results)
        missing = sum(result["comparison"][group]["missing_count"] for result in results)
        extra = sum(result["comparison"][group]["extra_count"] for result in results)
        precision = correct / (correct + extra) if correct + extra else 0.0
        recall = correct / expected if expected else 0.0
        aggregate.update({
            f"{group}_expected": expected,
            f"{group}_correct": correct,
            f"{group}_missing": missing,
            f"{group}_extra": extra,
            f"{group}_errors": missing + extra,
            f"{group}_accuracy": recall,
            f"{group}_precision": precision,
            f"{group}_recall": recall,
            f"{group}_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            f"{group}_exact_phrases": sum(result["comparison"][group]["exact"] for result in results),
        })
    aggregate["combined_f1"] = (
        aggregate["token_characters_f1"] + aggregate["components_f1"] + aggregate["tree_nodes_f1"]
    ) / 3
    return aggregate


def simulate_phrase_directory(
    model_root: Path = DEFAULT_MODEL_ROOT,
    phrase_dir: Path = DEFAULT_PHRASE_DIR,
    expected_dir: Path = DEFAULT_EXPECTED_DIR,
    obtained_dir: Path = DEFAULT_OBTAINED_DIR,
    comparison_dir: Path = DEFAULT_COMPARISON_DIR,
    timeout: int = 300,
    target_model: str | None = None,
) -> dict[str, Any]:
    """Executa frases em diretórios por modelo e compara tokens/componentes SWPC."""
    cases = load_phrase_cases(phrase_dir, expected_dir)
    models = discover_models(model_root) if model_root.exists() else []
    if target_model:
        models = [
            model for model in models
            if model["name"].lower() == target_model.lower()
            or target_model.lower() in model["name"].lower()
        ]
    if not models:
        raise FileNotFoundError(f"Nenhum modelo treinado encontrado em {model_root}")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_comparison_dir = comparison_dir / run_id
    run_comparison_dir.mkdir(parents=True, exist_ok=False)
    print(
        f"[Simulação {run_id}] {len(cases)} frase(s), {len(models)} modelo(s).",
        flush=True,
    )
    print(f"Relatórios: {run_comparison_dir}", flush=True)
    detailed_rows: list[dict[str, Any]] = []
    model_summaries: list[dict[str, Any]] = []

    for model_index, model in enumerate(models, start=1):
        print(
            f"\n[{model_index}/{len(models)}] Modelo: {model['name']} "
            f"(backend: {model['backend']})",
            flush=True,
        )
        safe_model = _safe_output_name(model["name"])
        model_output_dir = obtained_dir / safe_model / run_id
        model_output_dir.mkdir(parents=True, exist_ok=False)
        runner: TransformersAdapterRunner | None = None
        if model["backend"] == "transformers_peft":
            print("  Carregando modelo-base e adaptador PEFT...", flush=True)
            runner = TransformersAdapterRunner(model["trained_model"])
            model_execution = {"backend": model["backend"]}
        elif model.get("ollama_model"):
            tag = model["ollama_model"]
            print(f"  Usando modelo Ollama: {tag}", flush=True)
            model_execution = {"backend": model["backend"], "ollama_tag": tag}
        else:
            tag = ollama_tag(model["name"], run_id)
            print(f"  Criando modelo Ollama {tag} a partir de {model['modelfile']}...", flush=True)
            created = subprocess.run(
                ["ollama", "create", tag, "-f", model["modelfile"]],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if created.returncode != 0:
                raise RuntimeError(f"Falha ao criar {model['name']}: {created.stderr.strip()}")
            model_execution = {"backend": model["backend"], "ollama_tag": tag}

        model_results: list[dict[str, Any]] = []
        try:
            for phrase_index, case in enumerate(cases, start=1):
                print(
                    f"  [{phrase_index}/{len(cases)}] Frase {case['id']}: {case['phrase']}",
                    flush=True,
                )
                phrase_started = perf_counter()
                prompt = build_phrase_comparison_prompt(case["phrase"])
                result = (
                    runner.run_for_comparison(case["phrase"])
                    if runner
                    else run_ollama_prompt(tag, prompt, timeout, max_tokens=2048)
                )
                response = result.get("response", "")
                structured_response, parse_error = _parse_structured_response(response)
                compared_output = structured_response or {"tokens": [], "token_trees": []}
                comparison = compare_token_components(case["expected"], compared_output)
                response_tokens = compared_output["tokens"]
                response_trees = compared_output["token_trees"]
                response_components = [
                    component
                    for token in response_trees
                    for component in _node_components(token["characters"])
                ]
                generation_ok = bool(result.get("ok"))
                format_ok = structured_response is not None
                response_ok = generation_ok and format_ok
                elapsed = perf_counter() - phrase_started
                result_file = model_output_dir / f"{_safe_output_name(case['id'])}.json"
                payload = {
                    "run_id": run_id,
                    "model": model["name"],
                    "backend": model["backend"],
                    "phrase_id": case["id"],
                    "phrase_file": str(case["phrase_path"]),
                    "expected_file": str(case["expected_path"]),
                    "phrase": case["phrase"],
                    "response": response,
                    "generation_ok": generation_ok,
                    "format_ok": format_ok,
                    "response_ok": response_ok,
                    "response_error": result.get("stderr", ""),
                    "structured_response": structured_response,
                    "format_error": parse_error,
                    "response_tokens": response_tokens,
                    "response_components": response_components,
                    "response_trees": response_trees,
                    "comparison": comparison,
                    "timing": {
                        "started_at": result.get("started_at"),
                        "completed_at": result.get("completed_at"),
                    },
                }
                result_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                model_result = {
                    "ok": response_ok,
                    "generation_ok": generation_ok,
                    "format_ok": format_ok,
                    "comparison": comparison,
                    "phrase_id": case["id"],
                    "phrase": case["phrase"],
                    "response_file": str(result_file),
                }
                model_results.append(model_result)
                if not generation_ok:
                    phrase_status = f"FALHA de geração: {result.get('stderr') or 'sem detalhes'}"
                elif not format_ok:
                    phrase_status = f"JSON inválido: {parse_error}"
                else:
                    phrase_status = f"OK | F1 parcial {comparison['combined_f1']:.1%}"
                print(f"    Concluída em {elapsed:.1f}s — {phrase_status}", flush=True)
                detailed_rows.append({
                    "model": model["name"],
                    "phrase_id": case["id"],
                    "phrase": case["phrase"],
                    "generation_ok": generation_ok,
                    "format_ok": format_ok,
                    "response_ok": response_ok,
                    "format_error": parse_error or "",
                    "response_file": str(result_file),
                    "expected_tokens": json.dumps(comparison["tokens"]["expected"], ensure_ascii=False),
                    "response_tokens": json.dumps(response_tokens, ensure_ascii=False),
                    "matched_tokens": json.dumps(comparison["tokens"]["matched"], ensure_ascii=False),
                    "missing_tokens": json.dumps(comparison["tokens"]["missing"], ensure_ascii=False),
                    "extra_tokens": json.dumps(comparison["tokens"]["extra"], ensure_ascii=False),
                    "token_correct": comparison["tokens"]["correct_count"],
                    "token_errors": comparison["tokens"]["error_count"],
                    "token_accuracy": comparison["tokens"]["recall"],
                    "token_precision": comparison["tokens"]["precision"],
                    "token_recall": comparison["tokens"]["recall"],
                    "token_f1": comparison["tokens"]["f1"],
                    "expected_token_characters": json.dumps(
                        comparison["token_characters"]["expected"], ensure_ascii=False
                    ),
                    "matched_token_characters": json.dumps(
                        comparison["token_characters"]["matched"], ensure_ascii=False
                    ),
                    "missing_token_characters": json.dumps(
                        comparison["token_characters"]["missing"], ensure_ascii=False
                    ),
                    "extra_token_characters": json.dumps(
                        comparison["token_characters"]["extra"], ensure_ascii=False
                    ),
                    "expected_components": json.dumps(comparison["components"]["expected"], ensure_ascii=False),
                    "response_components": json.dumps(response_components, ensure_ascii=False),
                    "matched_components": json.dumps(comparison["components"]["matched"], ensure_ascii=False),
                    "missing_components": json.dumps(comparison["components"]["missing"], ensure_ascii=False),
                    "extra_components": json.dumps(comparison["components"]["extra"], ensure_ascii=False),
                    "component_correct": comparison["components"]["correct_count"],
                    "component_errors": comparison["components"]["error_count"],
                    "component_accuracy": comparison["components"]["recall"],
                    "component_precision": comparison["components"]["precision"],
                    "component_recall": comparison["components"]["recall"],
                    "component_f1": comparison["components"]["f1"],
                    "expected_trees": json.dumps(
                        _reference_token_trees(case["expected"]), ensure_ascii=False
                    ),
                    "response_trees": json.dumps(response_trees, ensure_ascii=False),
                    "expected_tree_nodes": json.dumps(comparison["tree_nodes"]["expected"], ensure_ascii=False),
                    "matched_tree_nodes": json.dumps(comparison["tree_nodes"]["matched"], ensure_ascii=False),
                    "missing_tree_nodes": json.dumps(comparison["tree_nodes"]["missing"], ensure_ascii=False),
                    "extra_tree_nodes": json.dumps(comparison["tree_nodes"]["extra"], ensure_ascii=False),
                    "tree_node_correct": comparison["tree_nodes"]["correct_count"],
                    "tree_node_errors": comparison["tree_nodes"]["error_count"],
                    "tree_node_accuracy": comparison["tree_nodes"]["recall"],
                    "tree_node_precision": comparison["tree_nodes"]["precision"],
                    "tree_node_recall": comparison["tree_nodes"]["recall"],
                    "tree_node_f1": comparison["tree_nodes"]["f1"],
                    "token_character_correct": comparison["token_characters"]["correct_count"],
                    "token_character_errors": comparison["token_characters"]["error_count"],
                    "token_character_accuracy": comparison["token_characters"]["recall"],
                    "token_character_precision": comparison["token_characters"]["precision"],
                    "token_character_recall": comparison["token_characters"]["recall"],
                    "token_character_f1": comparison["token_characters"]["f1"],
                    "combined_f1": comparison["combined_f1"],
                    "exact_match": comparison["exact"],
                })
        finally:
            if runner is not None:
                del runner

        model_summary = _aggregate_directory_model(
            {**model, **model_execution},
            model_results,
        )
        model_summaries.append(model_summary)
        print(
            f"  Modelo {model['name']} concluído: "
            f"{model_summary['successful_responses']}/{model_summary['phrase_count']} "
            f"respostas válidas, F1 combinado {model_summary['combined_f1']:.1%}.",
            flush=True,
        )

    model_summaries.sort(
        key=lambda summary: (
            summary["combined_f1"],
            summary["exact_phrase_rate"],
            summary["tokens_accuracy"],
            summary["components_accuracy"],
        ),
        reverse=True,
    )
    for rank, summary in enumerate(model_summaries, start=1):
        summary["rank"] = rank
        summary["best_model"] = rank == 1

    summary_fields = [
        "rank", "best_model", "name", "kind", "backend", "phrase_count",
        "successful_responses", "failed_responses", "generation_failures", "format_failures",
        "exact_phrases", "exact_phrase_rate",
        "exact_token_phrases", "exact_tree_phrases",
        "tokens_expected", "tokens_correct", "tokens_missing", "tokens_extra", "tokens_errors",
        "tokens_accuracy", "tokens_precision", "tokens_recall", "tokens_f1",
        "token_characters_expected", "token_characters_correct", "token_characters_missing",
        "token_characters_extra", "token_characters_errors", "token_characters_accuracy",
        "token_characters_precision", "token_characters_recall", "token_characters_f1",
        "components_expected", "components_correct", "components_missing",
        "components_extra", "components_errors", "components_accuracy", "components_precision",
        "components_recall", "components_f1", "components_exact_phrases",
        "tree_nodes_expected", "tree_nodes_correct", "tree_nodes_missing", "tree_nodes_extra",
        "tree_nodes_errors", "tree_nodes_accuracy", "tree_nodes_precision", "tree_nodes_recall",
        "tree_nodes_f1", "tree_nodes_exact_phrases", "combined_f1",
    ]
    detail_fields = [
        "model", "phrase_id", "phrase", "generation_ok", "format_ok", "response_ok",
        "format_error", "response_file", "expected_tokens",
        "response_tokens", "matched_tokens", "missing_tokens", "extra_tokens", "token_correct",
        "token_errors", "token_accuracy", "token_precision", "token_recall", "token_f1",
        "expected_token_characters", "matched_token_characters", "missing_token_characters",
        "extra_token_characters",
        "token_character_correct", "token_character_errors", "token_character_accuracy",
        "token_character_precision", "token_character_recall", "token_character_f1",
        "expected_components", "response_components", "matched_components", "missing_components", "extra_components",
        "component_correct", "component_errors", "component_accuracy", "component_precision",
        "component_recall", "component_f1", "expected_trees", "response_trees",
        "expected_tree_nodes", "matched_tree_nodes",
        "missing_tree_nodes", "extra_tree_nodes", "tree_node_correct", "tree_node_errors",
        "tree_node_accuracy", "tree_node_precision", "tree_node_recall", "tree_node_f1",
        "combined_f1", "exact_match",
    ]
    summary_path = run_comparison_dir / "resumo_modelos.tsv"
    details_path = run_comparison_dir / "comparacao_frases.tsv"
    _write_tsv(summary_path, summary_fields, model_summaries)
    _write_tsv(details_path, detail_fields, detailed_rows)
    best_model = model_summaries[0]["name"]
    manifest = {
        "run_id": run_id,
        "phrase_count": len(cases),
        "model_count": len(models),
        "best_model": best_model,
        "ranking_metric": (
            "média do F1 micro de caracteres dos tokens, componentes SWPC e subárvores; "
            "desempate por taxa de frases exatas"
        ),
        "score_scale": "métricas entre 0 e 1",
        "reports": {
            "summary_tsv": str(summary_path),
            "phrase_comparison_tsv": str(details_path),
        },
        "models": model_summaries,
    }
    manifest_path = run_comparison_dir / "resultado.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (comparison_dir / "latest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print("\nRanking final:", flush=True)
    print("pos | modelo | F1 combinado | frases exatas | respostas válidas", flush=True)
    for summary in model_summaries:
        print(
            f"{summary['rank']} | {summary['name']} | {summary['combined_f1']:.2%} | "
            f"{summary['exact_phrases']}/{summary['phrase_count']} | "
            f"{summary['successful_responses']}/{summary['phrase_count']}",
            flush=True,
        )
    print(f"Melhor modelo: {best_model}", flush=True)
    print(f"Resumo TSV: {summary_path}", flush=True)
    print(f"Detalhes TSV: {details_path}", flush=True)
    return {
        **manifest,
        "comparison_dir": str(run_comparison_dir),
        "manifest_path": str(manifest_path),
    }


def extract_pdf_text(pdf_path: Path, timeout: int = 300) -> str:
    if not pdf_path.is_file():
        raise FileNotFoundError(f"Documento do teste final não encontrado: {pdf_path}")
    pdftotext = shutil.which("pdftotext")
    if pdftotext is None:
        raise FileNotFoundError(
            "O executável 'pdftotext' não foi encontrado no PATH. "
            "Instale o Poppler para extrair texto do PDF."
        )

    try:
        result = subprocess.run(
            [pdftotext, "-layout", str(pdf_path), "-"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Tempo limite ao extrair texto de {pdf_path}.") from exc
    if result.returncode != 0:
        raise RuntimeError(f"Falha ao extrair texto de {pdf_path}: {result.stderr.strip()}")
    document_text = result.stdout.strip()
    if not document_text:
        raise ValueError(f"Nenhum texto extraível encontrado em {pdf_path}")
    return document_text


def build_final_test_prompt(document_text: str) -> str:
    return (
        "请分析以下汉字构形学测试文档，并逐题给出有依据的回答。"
        "解释汉字结构时，请区分共时构形与历时字源；遇到资料不足的题目，"
        "请明确指出缺少的信息，不要猜测。PDF中的图片未必包含在以下提取文本中，"
        "若题目依赖图片，请说明无法仅凭文本确认。请用中文作答，并按题号组织答案。\n\n"
        f"文档内容：\n{document_text}"
    )


def load_professor_prompt(prompt_path: Path = DEFAULT_PROFESSOR_PROMPT, timeout: int = 300) -> str:
    """Carrega o texto do prompt do professor a partir de arquivo txt, md ou pdf."""
    if prompt_path.is_file():
        if prompt_path.suffix.lower() == ".pdf":
            return extract_pdf_text(prompt_path, timeout=timeout)
        return prompt_path.read_text(encoding="utf-8").strip()

    for ext in (".txt", ".md", ".pdf"):
        candidate = prompt_path.with_suffix(ext)
        if candidate.is_file():
            if ext == ".pdf":
                return extract_pdf_text(candidate, timeout=timeout)
            return candidate.read_text(encoding="utf-8").strip()

    test_candidate = ROOT / "assets" / "test" / prompt_path.name
    if test_candidate.is_file():
        if test_candidate.suffix.lower() == ".pdf":
            return extract_pdf_text(test_candidate, timeout=timeout)
        return test_candidate.read_text(encoding="utf-8").strip()

    raise FileNotFoundError(f"Arquivo de prompt do professor não encontrado: {prompt_path}")


def discover_models(model_root: Path) -> list[dict[str, Any]]:
    catalog_path = model_root / MODEL_CATALOG_NAME
    if catalog_path.exists():
        models: list[dict[str, Any]] = []
        for line in catalog_path.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if not name:
                continue

            if name == "FINAL":
                kind = "final"
                modelfile = model_root / "final" / "FINAL" / "Modelfile.FINAL"
                manifest_path = model_root / "final" / "FINAL" / "FINAL_manifest.json"
            elif re.fullmatch(r"RELEASE_\d+", name):
                kind = "release"
                modelfile = model_root / "releases" / name / f"Modelfile.{name}"
                manifest_path = model_root / "releases" / name / f"{name}_manifest.json"
            elif re.fullmatch(r"[A-Za-z0-9_-]+_snapshot", name):
                round_name = name.removesuffix("_snapshot")
                if round_name not in EXPERIMENTO_SNAPSHOT_ROUNDS:
                    continue
                kind = "snapshot"
                modelfile = model_root / "snapshots" / name / f"Modelfile.{round_name}.snapshot"
                manifest_path = model_root / "snapshots" / name / f"{round_name}_snapshot_manifest.json"
            else:
                raise ValueError(f"Nome de modelo invalido no catalogo {catalog_path}: {name}")

            if not modelfile.is_file():
                raise FileNotFoundError(f"Modelfile listado no catalogo nao encontrado: {modelfile}")
            model = {"name": name, "kind": kind, "modelfile": str(modelfile)}
            ollama_model = _resolve_ollama_model_tag(manifest_path)
            trained_model = None if ollama_model else _resolve_trained_model(model_root, manifest_path)
            if ollama_model:
                model["backend"] = "ollama"
                model["ollama_model"] = ollama_model
            elif trained_model is not None:
                model["backend"] = "transformers_peft"
                model["trained_model"] = trained_model
            else:
                model["backend"] = "ollama"
            models.append(model)
        return models

    models: list[dict[str, Any]] = []
    snapshots = model_root / "snapshots"
    for modelfile in sorted(snapshots.glob("*/Modelfile.*.snapshot")):
        round_name = modelfile.parent.name.removesuffix("_snapshot")
        if round_name not in EXPERIMENTO_SNAPSHOT_ROUNDS:
            continue
        manifest_path = modelfile.parent / f"{round_name}_snapshot_manifest.json"
        model = {"name": modelfile.parent.name, "kind": "snapshot", "modelfile": str(modelfile)}
        ollama_model = _resolve_ollama_model_tag(manifest_path)
        trained_model = None if ollama_model else _resolve_trained_model(model_root, manifest_path)
        if ollama_model:
            model["backend"] = "ollama"
            model["ollama_model"] = ollama_model
        elif trained_model is not None:
            model["backend"] = "transformers_peft"
            model["trained_model"] = trained_model
        else:
            model["backend"] = "ollama"
        models.append(model)
    releases = model_root / "releases"
    for modelfile in sorted(releases.glob("RELEASE_*/Modelfile.RELEASE_*")):
        model = {"name": modelfile.parent.name, "kind": "release", "modelfile": str(modelfile)}
        manifest_path = modelfile.parent / f"{modelfile.parent.name}_manifest.json"
        ollama_model = _resolve_ollama_model_tag(manifest_path)
        trained_model = None if ollama_model else _resolve_trained_model(model_root, manifest_path)
        if ollama_model:
            model["backend"] = "ollama"
            model["ollama_model"] = ollama_model
        elif trained_model is not None:
            model["backend"] = "transformers_peft"
            model["trained_model"] = trained_model
        else:
            model["backend"] = "ollama"
        models.append(model)
    final = model_root / "final" / "FINAL" / "Modelfile.FINAL"
    if final.exists():
        model = {"name": "FINAL", "kind": "final", "modelfile": str(final)}
        manifest_path = final.parent / "FINAL_manifest.json"
        ollama_model = _resolve_ollama_model_tag(manifest_path)
        trained_model = None if ollama_model else _resolve_trained_model(model_root, manifest_path)
        if ollama_model:
            model["backend"] = "ollama"
            model["ollama_model"] = ollama_model
        elif trained_model is not None:
            model["backend"] = "transformers_peft"
            model["trained_model"] = trained_model
        else:
            model["backend"] = "ollama"
        models.append(model)
    release = model_root / "release" / "Modelfile.release"
    if release.exists() and not any(releases.glob("RELEASE_*/Modelfile.RELEASE_*")):
        model = {"name": "release", "kind": "release", "modelfile": str(release)}
        trained_model = _resolve_trained_model(
            model_root,
            release.parent / "release_manifest.json",
        )
        if trained_model is not None:
            model["backend"] = "transformers_peft"
            model["trained_model"] = trained_model
        else:
            model["backend"] = "ollama"
        models.append(model)
    return models


def ollama_tag(name: str, run_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-").lower()
    return f"swpc-sim-{safe}-{run_id}"


def _strip_verbatim_phrase_echo(reference: str, response: str) -> str:
    """Remove repetições literais da frase completa (4+ Hanzi) para não premiar mero eco do enunciado."""
    clean_ref = reference.strip()
    ref_chars = set(CHINESE_RE.findall(clean_ref))
    if len(ref_chars) >= 4 and clean_ref:
        return response.replace(clean_ref, " ")
    return response


def _score_phrase_metrics(phrase: str, response: str) -> dict[str, Any]:
    """Calcula F1, precisão, recall e caracteres reconhecidos sem usar o banco como referência."""
    filtered_response = _strip_verbatim_phrase_echo(phrase, response)
    input_characters = set(CHINESE_RE.findall(phrase))
    response_characters = set(CHINESE_RE.findall(filtered_response))
    if not input_characters or not response_characters:
        return {
            "score": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "recognized_characters": [],
        }
    recognized_characters = input_characters.intersection(response_characters)
    precision = len(recognized_characters) / len(response_characters)
    recall = len(recognized_characters) / len(input_characters)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "score": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "recognized_characters": sorted(recognized_characters),
    }


def run_ollama(tag: str, phrase: str, timeout: int) -> dict[str, Any]:
    prompt = (
        "Analise a frase chinesa abaixo conforme o conhecimento do modelo. "
        "Responda somente com a analise, sem explicar esta instrucao.\n\n"
        f"Frase: {phrase}"
    )
    result = run_ollama_prompt(tag, prompt, timeout)
    metrics = _score_phrase_metrics(phrase, result["response"])
    return {
        **result,
        "phrase": phrase,
        **metrics,
    }


def run_ollama_prompt(
    tag: str,
    prompt: str,
    timeout: int,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    max_tokens = max_tokens if max_tokens is not None else (256 if len(prompt) < 500 else 1536)

    try:
        completed = requests.post(
            f"{OLLAMA_URL}/api/generate",
            json={
                "model": tag,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "num_predict": max_tokens,
                    "stop": ["<|eot_id|>", "<|im_end|>", "|<|im_end|>"],
                },
            },
            timeout=timeout,
        )

        completed.raise_for_status()
        response_data = completed.json()

        return {
            "response": response_data.get("response", "").strip(),
            "stderr": "",
            "return_code": 0,
            "started_at": started.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "ok": True,
        }

    except requests.ReadTimeout as exc:
        return {
            "response": "",
            "stderr": str(exc),
            "return_code": 1,
            "started_at": started.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "ok": False,
        }
    except requests.RequestException as exc:
        # Fallback para execução via subprocess caso o daemon HTTP não responda
        # ou esteja sendo mockado em testes unitários
        try:
            completed_proc = subprocess.run(
                ["ollama", "run", tag, prompt],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            return {
                "response": completed_proc.stdout.strip(),
                "stderr": completed_proc.stderr.strip(),
                "return_code": completed_proc.returncode,
                "started_at": started.isoformat(),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "ok": completed_proc.returncode == 0,
            }
        except Exception:
            return {
                "response": "",
                "stderr": str(exc),
                "return_code": 1,
                "started_at": started.isoformat(),
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "ok": False,
            }

def validate_ollama_model(model_name: str, required: bool = True) -> bool:
    """
    Verifica se o modelo está disponível no servidor Ollama.
    Retorna True se encontrado; se required=True e não disponível, lança exceção.
    """
    try:
        response = requests.get(
            f"{OLLAMA_URL}/api/tags",
            timeout=10,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        if required:
            raise RuntimeError(
                "Não foi possível acessar o servidor Ollama. "
                "Verifique se o serviço está em execução. "
                f"Detalhes: {exc}"
            ) from exc
        return False

    installed_models = [
        model.get("name", "")
        for model in response.json().get("models", [])
    ]

    has_model = any(
        name == model_name or name.startswith(f"{model_name}:") or model_name.startswith(f"{name}:")
        for name in installed_models
    )

    if not has_model:
        if required:
            raise FileNotFoundError(
                f"O modelo '{model_name}' não está instalado no Ollama.\n"
                f"Execute: ollama pull {model_name}"
            )
        return False

    print(f"Modelo Ollama disponível: {model_name}")
    return True


def score_character_overlap(reference: str, response: str) -> float:
    """Calcula F1 do conjunto de caracteres chineses entre entrada e análise (sem eco literal da frase)."""
    filtered_response = _strip_verbatim_phrase_echo(reference, response)
    reference_characters = set(CHINESE_RE.findall(reference))
    response_characters = set(CHINESE_RE.findall(filtered_response))
    if not reference_characters or not response_characters:
        return 0.0
    overlap = reference_characters.intersection(response_characters)
    precision = len(overlap) / len(response_characters)
    recall = len(overlap) / len(reference_characters)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


class TransformersAdapterRunner:
    """Carrega uma vez um modelo-base e seu adaptador PEFT para o experimento."""

    def __init__(self, trained_model: dict[str, str]) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Executar snapshots LoRA/QLoRA requer torch, transformers e peft. "
                "Instale as dependências de requirements.txt."
            ) from exc

        method = trained_model["method"]
        if method not in {"lora", "qlora"}:
            raise ValueError(f"Método PEFT não suportado para experimento: {method}")

        use_cuda = torch.cuda.is_available()
        if method == "qlora" and not use_cuda:
            raise RuntimeError("O experimento de um adaptador QLoRA requer uma GPU CUDA disponível.")

        precision = trained_model["precision"]
        if not use_cuda:
            compute_dtype = torch.float32
        elif precision == "bf16":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("O adaptador foi treinado em bf16, mas a GPU atual não oferece suporte a bfloat16.")
            compute_dtype = torch.bfloat16
        elif precision == "fp16":
            compute_dtype = torch.float16
        else:
            compute_dtype = torch.float32

        model_kwargs: dict[str, Any] = {"torch_dtype": compute_dtype}
        if use_cuda:
            model_kwargs["device_map"] = "auto"
        if method == "qlora":
            try:
                import_module("bitsandbytes")
            except ImportError as exc:
                raise RuntimeError("O experimento de adaptadores QLoRA requer bitsandbytes instalado.") from exc
            from transformers import BitsAndBytesConfig

            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(trained_model["base_model"])
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(trained_model["base_model"], **model_kwargs)
        self.model = PeftModel.from_pretrained(base_model, trained_model["adapter_dir"])
        self.model.eval()

    def run(self, phrase: str) -> dict[str, Any]:
        prompt = (
            "Analise a frase chinesa abaixo conforme o conhecimento do modelo. "
            "Responda somente com a analise, sem explicar esta instrucao.\n\n"
            f"Frase: {phrase}"
        )
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        result = self._generate(prompt, max_new_tokens=256)
        metrics = _score_phrase_metrics(phrase, result["response"])
        return {
            **result,
            "phrase": phrase,
            **metrics,
        }

    def run_for_comparison(self, phrase: str) -> dict[str, Any]:
        prompt = build_phrase_comparison_prompt(phrase)
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return {**self._generate(prompt, max_new_tokens=2048), "phrase": phrase}

    def run_document(self, document_text: str) -> dict[str, Any]:
        prompt = build_final_test_prompt(document_text)
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        return self._generate(prompt, max_new_tokens=1024)

    def _generate(
        self,
        prompt: str,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = getattr(self.model, "device", None)
        if device is not None:
            inputs = {key: value.to(device) for key, value in inputs.items()}

        started = datetime.now(timezone.utc)
        import torch

        with torch.inference_mode():
            generated = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        prompt_length = inputs["input_ids"].shape[-1]
        response = self.tokenizer.decode(generated[0][prompt_length:], skip_special_tokens=True).strip()
        return {
            "response": response,
            "stderr": "",
            "return_code": 0,
            "started_at": started.isoformat(),
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "ok": True,
        }


def summarize_model(results: list[dict[str, Any]], threshold: float) -> dict[str, Any]:
    above = sum(result["score"] >= threshold for result in results)
    below = len(results) - above
    return {
        "analyzed_files": len(results),
        "above_threshold": above,
        "below_threshold": below,
        "average_score": round(sum(result["score"] for result in results) / len(results), 4) if results else 0.0,
        "average_precision": round(sum(result.get("precision", 0.0) for result in results) / len(results), 4)
        if results
        else 0.0,
        "average_recall": round(sum(result.get("recall", 0.0) for result in results) / len(results), 4)
        if results
        else 0.0,
        "threshold": threshold,
    }


def format_summary(result: dict[str, Any]) -> str:
    lines = [
        "Resumo do experimento",
        "modelo | analisados | acima | abaixo | precisao | recall | F1",
    ]
    for model in result["models"]:
        lines.append(
            f"{model['name']} | {model['analyzed_files']} | "
            f"{model['above_threshold']} | {model['below_threshold']} | "
            f"{model['average_precision']:.2%} | "
            f"{model['average_recall']:.2%} | "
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
    final_test_pdf: Path = DEFAULT_FINAL_TEST_PDF,
    final_test_output_dir: Path = DEFAULT_FINAL_TEST_OUTPUT,
    professor_prompt_path: Path | None = None,
    professor_test_output_dir: Path = DEFAULT_PROFESSOR_TEST_OUTPUT,
    include_baseline: bool = True,
    target_model: str | None = None,
    only_professor_prompt: bool = False,
    only_phrases: bool = False,
) -> dict[str, Any]:

    if only_professor_prompt and only_phrases:
        raise ValueError("Não é possível usar only_professor_prompt e only_phrases simultaneamente.")

    # 1. Descobre os modelos treinados.
    models = discover_models(model_root) if model_root.exists() else []
    if not models and not only_professor_prompt and not only_phrases and target_model is None:
        raise FileNotFoundError(f"Nenhum snapshot/release encontrado em {model_root}")

    # 2. Verifica baseline no Ollama se solicitado
    baseline_available = False
    if include_baseline:
        try:
            baseline_available = validate_ollama_model(BASE_MODEL_OLLAMA, required=False)
        except Exception:
            baseline_available = False

    # Adiciona o modelo puro antes dos modelos treinados como baseline da avaliação
    if include_baseline and baseline_available:
        baseline_model = {
            "name": BASE_MODEL_NAME,
            "kind": "baseline",
            "backend": "ollama",
            "ollama_model": BASE_MODEL_OLLAMA,
        }
        models = [
            model for model in models
            if model.get("ollama_model") != BASE_MODEL_OLLAMA
            and model["name"] != BASE_MODEL_NAME
        ]
        models.insert(0, baseline_model)

    if not models:
        raise FileNotFoundError(f"Nenhum snapshot/release encontrado em {model_root}")

    # Filtra por modelo específico se solicitado
    if target_model:
        filtered = [
            m for m in models
            if m["name"].lower() == target_model.lower() or target_model.lower() in m["name"].lower()
        ]
        if not filtered:
            available_names = ", ".join(m["name"] for m in models)
            raise ValueError(f"Modelo '{target_model}' não encontrado. Modelos disponíveis: {available_names}")
        models = filtered

    skip_final_pdf = only_professor_prompt or only_phrases

    # 3. Carrega o prompt de teste do professor para execução no início
    if only_professor_prompt and professor_prompt_path is None:
        professor_prompt_path = DEFAULT_PROFESSOR_PROMPT

    professor_prompt_text = ""
    if professor_prompt_path is not None and not only_phrases:
        try:
            professor_prompt_text = load_professor_prompt(professor_prompt_path, timeout=timeout)
            print(f"[Prompt do Professor] Carregado ({len(professor_prompt_text)} caracteres) de {professor_prompt_path}")
        except Exception as exc:
            if only_professor_prompt:
                raise
            print(f"[Prompt do Professor] Aviso: Não foi possível carregar prompt ({exc})")

    phrases = [] if only_professor_prompt else load_phrases(phrases_path, count)
    document_text = "" if skip_final_pdf else extract_pdf_text(final_test_pdf, timeout)
    document_prompt = "" if skip_final_pdf else build_final_test_prompt(document_text)
    execution_timestamp = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    final_test_run_dir = final_test_output_dir / run_id
    if not skip_final_pdf:
        final_test_run_dir.mkdir(parents=True, exist_ok=False)

    professor_test_run_dir = professor_test_output_dir / run_id
    if professor_prompt_text:
        professor_test_run_dir.mkdir(parents=True, exist_ok=True)

    model_results: list[dict[str, Any]] = []
    detailed_model_results: list[dict[str, Any]] = []
    final_test_results: list[dict[str, Any]] = []
    professor_test_results: list[dict[str, Any]] = []

    for idx, model in enumerate(models, start=1):
        print(f"\n[{idx}/{len(models)}] === Avaliando modelo: {model['name']} ===", flush=True)
        prof_test_result: dict[str, Any] | None = None
        results: list[dict[str, Any]] = []
        final_test_result: dict[str, Any] | None = None

        if model["backend"] == "transformers_peft":
            runner = TransformersAdapterRunner(model["trained_model"])
            try:
                # Executa o prompt do professor no início da avaliação
                if professor_prompt_text:
                    print(f"  -> [1/3] Executando Prompt do Professor para {model['name']}...", flush=True)
                    prof_test_result = runner.run_document(professor_prompt_text)
                if not only_professor_prompt:
                    print(f"  -> [2/3] Avaliando {len(phrases)} frase(s) para {model['name']}...", flush=True)
                    results = [runner.run(phrase) for phrase in phrases]
                if not skip_final_pdf:
                    print(f"  -> [3/3] Executando PDF de teste oficial para {model['name']}...", flush=True)
                    final_test_result = runner.run_document(document_text)
            finally:
                del runner
            model_execution = {"backend": model["backend"]}
        elif model.get("ollama_model"):
            tag = model["ollama_model"]
            # Executa o prompt do professor no início da avaliação
            if professor_prompt_text:
                print(f"  -> [1/3] Executando Prompt do Professor para {model['name']}...", flush=True)
                prof_test_result = run_ollama_prompt(tag, professor_prompt_text, timeout)
            if not only_professor_prompt:
                print(f"  -> [2/3] Avaliando {len(phrases)} frase(s) para {model['name']}...", flush=True)
                results = [run_ollama(tag, phrase, timeout) for phrase in phrases]
            if not skip_final_pdf:
                print(f"  -> [3/3] Executando PDF de teste oficial para {model['name']}...", flush=True)
                final_test_result = run_ollama_prompt(tag, document_prompt, timeout)
            model_execution = {"backend": model["backend"], "ollama_tag": tag}
        else:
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
            # Executa o prompt do professor no início da avaliação
            if professor_prompt_text:
                print(f"  -> [1/3] Executando Prompt do Professor para {model['name']}...", flush=True)
                prof_test_result = run_ollama_prompt(tag, professor_prompt_text, timeout)
            if not only_professor_prompt:
                print(f"  -> [2/3] Avaliando {len(phrases)} frase(s) para {model['name']}...", flush=True)
                results = [run_ollama(tag, phrase, timeout) for phrase in phrases]
            if not skip_final_pdf:
                print(f"  -> [3/3] Executando PDF de teste oficial para {model['name']}...", flush=True)
                final_test_result = run_ollama_prompt(tag, document_prompt, timeout)
            model_execution = {"backend": model["backend"], "ollama_tag": tag}

        if prof_test_result is not None:
            prof_model_result = {
                "name": model["name"],
                "kind": model["kind"],
                "backend": model["backend"],
                "ollama_tag": model_execution.get("ollama_tag"),
                "input_prompt": str(professor_prompt_path),
                "input_characters": len(professor_prompt_text),
                **prof_test_result,
            }
            (professor_test_run_dir / f"{model['name']}.json").write_text(
                json.dumps(prof_model_result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (professor_test_run_dir / f"{model['name']}.md").write_text(
                f"# {model['name']} - Avaliação do Prompt do Professor\n\n"
                f"Prompt: `{professor_prompt_path}`\n\n"
                f"{prof_test_result['response']}\n",
                encoding="utf-8",
            )
            professor_test_results.append(prof_model_result)

        final_test_model_result: dict[str, Any] | None = None
        if final_test_result is not None:
            final_test_model_result = {
                "name": model["name"],
                "kind": model["kind"],
                "backend": model["backend"],
                "ollama_tag": model_execution.get("ollama_tag"),
                "input_pdf": str(final_test_pdf),
                "input_characters": len(document_text),
                **final_test_result,
            }
            (final_test_run_dir / f"{model['name']}.json").write_text(
                json.dumps(final_test_model_result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            (final_test_run_dir / f"{model['name']}.md").write_text(
                f"# {model['name']}\n\n"
                f"Documento: `{final_test_pdf}`\n\n"
                f"{final_test_result['response']}\n",
                encoding="utf-8",
            )
            final_test_results.append(final_test_model_result)

        model_result = {
            **model,
            **model_execution,
            "results": results,
            "summary": summarize_model(results, threshold),
            "final_test": final_test_model_result,
            "professor_test": prof_test_result,
        }
        (run_dir / f"{model['name']}.json").write_text(
            json.dumps(model_result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        detailed_model_results.append(model_result)
        model_results.append({
            "name": model["name"],
            "kind": model["kind"],
            "backend": model["backend"],
            **model_result["summary"],
        })

    kind_priority = {"baseline": 0, "snapshot": 1, "release": 2, "final": 3}
    best_idx = max(
        range(len(model_results)),
        key=lambda idx: (
            model_results[idx]["average_score"],
            kind_priority.get(model_results[idx].get("kind", ""), 0),
            idx,
        ),
    )
    best_model = model_results[best_idx]

    manifest = {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "phrase_count": len(phrases),
        "model_count": len(model_results),
        "score_rule": (
            "F1 da sobreposicao de caracteres chineses unicos da frase com a analise "
            "(descontando eco literal da frase completa, sem consultar o banco)"
        ),
        "best_model": best_model["name"],
        "models": model_results,
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "latest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_text = format_summary(manifest)
    (run_dir / "summary.txt").write_text(summary_text, encoding="utf-8")
    (output_dir / "comparison_summary.txt").write_text(summary_text, encoding="utf-8")

    if professor_test_results:
        prof_manifest = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_prompt": str(professor_prompt_path),
            "input_characters": len(professor_prompt_text),
            "model_count": len(professor_test_results),
            "models": [
                {
                    "name": result["name"],
                    "kind": result["kind"],
                    "backend": result["backend"],
                    "response_file": f"{result['name']}.md",
                    "ok": result["ok"],
                }
                for result in professor_test_results
            ],
        }
        (professor_test_run_dir / "manifest.json").write_text(
            json.dumps(prof_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (professor_test_output_dir / "latest.json").write_text(
            json.dumps(prof_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    if not skip_final_pdf:
        final_test_manifest = {
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "input_pdf": str(final_test_pdf),
            "input_characters": len(document_text),
            "model_count": len(final_test_results),
            "models": [
                {
                    "name": result["name"],
                    "kind": result["kind"],
                    "backend": result["backend"],
                    "response_file": f"{result['name']}.md",
                    "ok": result["ok"],
                }
                for result in final_test_results
            ],
        }
        (final_test_run_dir / "manifest.json").write_text(
            json.dumps(final_test_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (final_test_output_dir / "latest.json").write_text(
            json.dumps(final_test_manifest, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    result_file = output_dir / f"{execution_timestamp}.json"
    complete_result = {
        **manifest,
        "execution_timestamp": execution_timestamp,
        "timeout": timeout,
        "threshold": threshold,
        "models": detailed_model_results,
    }
    result_file.write_text(json.dumps(complete_result, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "result_file": str(result_file),
        "final_test_dir": None if skip_final_pdf else str(final_test_run_dir),
        "professor_test_dir": str(professor_test_run_dir) if professor_prompt_text else None,
        **manifest,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa frases em modelos treinados e compara tokens/componentes SWPC."
    )
    parser.add_argument("--training-model-dir", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="Somente com --legacy.")
    parser.add_argument("--phrases", type=Path, default=PHRASES_FILE, help="Somente com --legacy.")
    parser.add_argument("--phrase-dir", type=Path, default=DEFAULT_PHRASE_DIR)
    parser.add_argument("--expected-dir", type=Path, default=DEFAULT_EXPECTED_DIR)
    parser.add_argument("--obtained-dir", type=Path, default=DEFAULT_OBTAINED_DIR)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON_DIR)
    parser.add_argument("--count", type=int, default=100, help="Limita frases no fluxo --legacy.")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--final-test-pdf", type=Path, default=DEFAULT_FINAL_TEST_PDF, help="Somente com --legacy.")
    parser.add_argument(
        "--final-test-output-dir", type=Path, default=DEFAULT_FINAL_TEST_OUTPUT, help="Somente com --legacy."
    )
    parser.add_argument("--professor-prompt", type=Path, default=DEFAULT_PROFESSOR_PROMPT, help="Somente com --legacy.")
    parser.add_argument(
        "--professor-test-output-dir",
        type=Path,
        default=DEFAULT_PROFESSOR_TEST_OUTPUT,
        help="Somente com --legacy.",
    )
    parser.add_argument(
        "--no-baseline",
        action="store_true",
        help="Não inclui o modelo baseline puro (somente com --legacy).",
    )
    parser.add_argument(
        "--only-professor-prompt",
        action="store_true",
        help="Executa APENAS o prompt do professor (somente com --legacy).",
    )
    parser.add_argument(
        "--only-phrases",
        action="store_true",
        help="Executa APENAS a análise de frases (somente com --legacy).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Executa apenas para um modelo treinado específico (ex: FINAL, dt1_snapshot).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Limiares de caracteres do experimento legado (somente com --legacy).",
    )
    parser.add_argument(
        "--legacy",
        action="store_true",
        help="Usa o fluxo anterior de comparação por caracteres e relatório JSON.",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold deve estar entre 0 e 1")
    if not args.legacy:
        legacy_only_options = {
            "--output-dir",
            "--phrases",
            "--count",
            "--final-test-pdf",
            "--final-test-output-dir",
            "--professor-prompt",
            "--professor-test-output-dir",
            "--no-baseline",
            "--only-professor-prompt",
            "--only-phrases",
            "--threshold",
        }
        requested_legacy_options = sorted(
            legacy_only_options.intersection(argument.split("=", maxsplit=1)[0] for argument in sys.argv[1:])
        )
        if requested_legacy_options:
            parser.error(f"{', '.join(requested_legacy_options)} requerem --legacy")
        result = simulate_phrase_directory(
            model_root=args.training_model_dir,
            phrase_dir=args.phrase_dir,
            expected_dir=args.expected_dir,
            obtained_dir=args.obtained_dir,
            comparison_dir=args.comparison_dir,
            timeout=args.timeout,
            target_model=args.model,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    kwargs: dict[str, Any] = {}
    if args.professor_prompt != DEFAULT_PROFESSOR_PROMPT or args.professor_test_output_dir != DEFAULT_PROFESSOR_TEST_OUTPUT or args.no_baseline:
        kwargs["professor_prompt_path"] = args.professor_prompt
        kwargs["professor_test_output_dir"] = args.professor_test_output_dir
        kwargs["include_baseline"] = not args.no_baseline
    elif "--professor-prompt" in sys.argv or args.training_model_dir == DEFAULT_MODEL_ROOT:
        kwargs["professor_prompt_path"] = args.professor_prompt
        kwargs["professor_test_output_dir"] = args.professor_test_output_dir
        kwargs["include_baseline"] = not args.no_baseline

    if args.only_professor_prompt:
        kwargs["only_professor_prompt"] = True
    if args.only_phrases:
        kwargs["only_phrases"] = True
    if args.model:
        kwargs["target_model"] = args.model

    result = simulate(
        args.training_model_dir,
        args.output_dir,
        args.phrases,
        args.count,
        args.timeout,
        args.threshold,
        args.final_test_pdf,
        args.final_test_output_dir,
        **kwargs,
    )
    print_summary(result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
