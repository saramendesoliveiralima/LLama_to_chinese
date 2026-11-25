"""Avalia snapshots/releases treinados via PEFT ou modelos publicados no Ollama."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import requests
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import Any

from src.output_directories import (
    FINAL_TEST_DIR_NAME,
    OUTPUTS_DIR_NAME,
    PROFESSOR_TEST_DIR_NAME,
    SIMULATIONS_DIR_NAME,
    TRAINING_MODEL_DIR_NAME,
)

ROOT = Path(__file__).resolve().parents[2]
BASE_MODEL_OLLAMA = "llama3.1:8b"
BASE_MODEL_NAME = "BASELINE_LLAMA3_1_8B"
OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL_ROOT = ROOT / OUTPUTS_DIR_NAME / TRAINING_MODEL_DIR_NAME
DEFAULT_OUTPUT = ROOT / OUTPUTS_DIR_NAME / SIMULATIONS_DIR_NAME
DEFAULT_FINAL_TEST_PDF = ROOT / "assets" / "test" / "Chinese_test_22082026_v03.pdf"
DEFAULT_FINAL_TEST_OUTPUT = ROOT / OUTPUTS_DIR_NAME / FINAL_TEST_DIR_NAME
DEFAULT_PROFESSOR_PROMPT = ROOT / "assets" / "prompt" / "prompt_professor_swpc_swwc.txt"
DEFAULT_PROFESSOR_TEST_OUTPUT = ROOT / OUTPUTS_DIR_NAME / PROFESSOR_TEST_DIR_NAME
PHRASES_FILE = Path(__file__).with_name("phrases.json")
CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
MODEL_CATALOG_NAME = "ia_llama_models.txt"
SIMULATION_SNAPSHOT_ROUNDS = frozenset({"dt1", "dt2", "dt3"})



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
                if round_name not in SIMULATION_SNAPSHOT_ROUNDS:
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
        if round_name not in SIMULATION_SNAPSHOT_ROUNDS:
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


def run_ollama_prompt(tag: str, prompt: str, timeout: int) -> dict[str, Any]:
    started = datetime.now(timezone.utc)
    max_tokens = 256 if len(prompt) < 500 else 1536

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
    """Carrega uma vez um modelo-base e seu adaptador PEFT para a simulação."""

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
            raise ValueError(f"Método PEFT não suportado para simulação: {method}")

        use_cuda = torch.cuda.is_available()
        if method == "qlora" and not use_cuda:
            raise RuntimeError("A simulação de um adaptador QLoRA requer uma GPU CUDA disponível.")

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
                raise RuntimeError("A simulação de adaptadores QLoRA requer bitsandbytes instalado.") from exc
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
        "Resumo da simulacao",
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
        description="Compara snapshots e releases treinados via Transformers/PEFT ou publicados no Ollama."
    )
    parser.add_argument("--training-model-dir", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--phrases", type=Path, default=PHRASES_FILE)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--final-test-pdf", type=Path, default=DEFAULT_FINAL_TEST_PDF)
    parser.add_argument("--final-test-output-dir", type=Path, default=DEFAULT_FINAL_TEST_OUTPUT)
    parser.add_argument("--professor-prompt", type=Path, default=DEFAULT_PROFESSOR_PROMPT)
    parser.add_argument("--professor-test-output-dir", type=Path, default=DEFAULT_PROFESSOR_TEST_OUTPUT)
    parser.add_argument("--no-baseline", action="store_true", help="Não inclui o modelo baseline puro na simulação")
    parser.add_argument(
        "--only-professor-prompt",
        action="store_true",
        help="Executa APENAS o prompt do professor (ignora avaliação de frases e PDF acadêmico).",
    )
    parser.add_argument(
        "--only-phrases",
        action="store_true",
        help="Executa APENAS a tradução/análise de frases (ignora prompt do professor e PDF acadêmico).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Executa apenas para um modelo específico (ex: FINAL, BASELINE_LLAMA3_1_8B, dt1_snapshot).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Pontuacao minima para classificar uma resposta como acima do limiar (0 a 1).",
    )
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold deve estar entre 0 e 1")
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
