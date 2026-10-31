"""Utilitários compartilhados para executar as etapas do pipeline."""

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from src.app_ia.pipeline.config import (
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PARQUET_DIR,
    ROUND_SIZES,
)


def log_step(title: str, message: str, **metrics: Any) -> None:
    timestamp = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"\n[{timestamp}] {title}")
    print(f"  -> {message}")
    for key, value in metrics.items():
        print(f"  - {key}: {value}")


def build_progress_callback() -> Callable[[int, int], None]:
    """Exibe o progresso da geração do dataset em incrementos de 10%."""
    last_percent = -1
    progress_started = False

    def report(processed: int, total: int) -> None:
        nonlocal last_percent, progress_started
        if total <= 0:
            return
        percent = min(100, (processed * 100 // total) // 10 * 10)
        if percent <= last_percent:
            return
        if not progress_started:
            print("  - progresso: ", end="", flush=True)
            progress_started = True
        else:
            print("\r  - progresso: ", end="", flush=True)
        print(f"{percent}%", end="", flush=True)
        last_percent = percent

    return report


def clean_work_dir(work_dir: Path) -> Path:
    work_dir.mkdir(parents=True, exist_ok=True)
    for child in work_dir.iterdir():
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    return work_dir


def cleanup_round_staging(
    work_dir: Path,
    round_name: str,
    extracted_dir: Path | None = None,
    artifacts: list[Path] | None = None,
) -> None:
    """Descarta diretórios e arquivos temporários da rodada em staging (work) para economizar disco."""
    if extracted_dir is not None and extracted_dir.exists():
        shutil.rmtree(extracted_dir, ignore_errors=True)
    round_extracted = work_dir / round_name
    if round_extracted.exists() and round_extracted.is_dir():
        shutil.rmtree(round_extracted, ignore_errors=True)
    if artifacts:
        for artifact in artifacts:
            if artifact.exists():
                if artifact.is_dir():
                    shutil.rmtree(artifact, ignore_errors=True)
                else:
                    artifact.unlink(missing_ok=True)


def ensure_round_zip(round_name: str, source_dir: Path) -> Path:
    zip_path = source_dir / f"{round_name}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Arquivo ZIP não encontrado para {round_name}: {zip_path}")
    return zip_path


def extract_txt_from_zip(zip_path: Path, destination_dir: Path) -> list[Path]:
    destination_dir.mkdir(parents=True, exist_ok=True)
    extracted_files: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        members = sorted(archive.infolist(), key=lambda item: item.filename)
        for member in members:
            if member.is_dir() or not member.filename.lower().endswith(".txt"):
                continue

            target_name = Path(member.filename).name
            if not target_name:
                continue

            safe_target = destination_dir / target_name
            with archive.open(member, "r") as source_handle, safe_target.open("wb") as target_handle:
                shutil.copyfileobj(source_handle, target_handle)
            extracted_files.append(safe_target)

    return sorted(extracted_files)


def build_ollama_modelfile(round_name: str, model_name: str, source_model: str | None = None) -> str:
    from_model = source_model or DEFAULT_OLLAMA_MODEL
    normalized_round = round_name.lower()
    suffix = (
        "final"
        if normalized_round == "final"
        else "snapshot"
        if normalized_round in ROUND_SIZES or normalized_round.startswith("parquet_") or "snapshot" in normalized_round
        else "release"
    )
    return (
        f"FROM {from_model}\n"
        "TEMPLATE \"\"\"\n"
        "{{ .Prompt }}\n"
        "\"\"\"\n"
        f"SYSTEM \"Modelo ajustado por fine-tuning supervisionado em rodadas para {model_name}. Versão {suffix} do ciclo {round_name}.\"\n"
        "PARAMETER temperature 0.1\n"
        "PARAMETER top_k 40\n"
        "PARAMETER top_p 0.9\n"
    )


def write_modelfile(
    model_path: Path,
    round_name: str,
    model_name: str,
    source_model: str | None = None,
) -> Path:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    content = build_ollama_modelfile(round_name, model_name, source_model)
    model_path.write_text(content, encoding="utf-8")
    return model_path


def resolve_round_source_model(training_model_dir: Path, round_name: str) -> str:
    """Resolve o modelo base para a rodada atual usando o snapshot anterior quando existir."""
    round_order = list(ROUND_SIZES.keys())
    if round_name == round_order[0]:
        return DEFAULT_OLLAMA_MODEL

    previous_round = round_order[round_order.index(round_name) - 1]
    previous_snapshot_dir = training_model_dir / "snapshots" / f"{previous_round}_snapshot"
    previous_manifest = previous_snapshot_dir / f"{previous_round}_snapshot_manifest.json"
    if previous_manifest.is_file():
        manifest = json.loads(previous_manifest.read_text(encoding="utf-8"))
        ollama_model = manifest.get("ollama_model")
        if isinstance(ollama_model, str) and ollama_model:
            return ollama_model

    release_candidates = sorted((training_model_dir / "releases").glob("RELEASE_*/RELEASE_*_manifest.json"))
    if release_candidates:
        manifest = json.loads(release_candidates[-1].read_text(encoding="utf-8"))
        ollama_model = manifest.get("ollama_model")
        if isinstance(ollama_model, str) and ollama_model:
            return ollama_model

    legacy_release_manifest = training_model_dir / "release" / "release_manifest.json"
    if legacy_release_manifest.is_file():
        manifest = json.loads(legacy_release_manifest.read_text(encoding="utf-8"))
        ollama_model = manifest.get("ollama_model")
        if isinstance(ollama_model, str) and ollama_model:
            return ollama_model

    return DEFAULT_OLLAMA_MODEL


def discover_parquet_files(parquet_dir: Path | str = DEFAULT_PARQUET_DIR) -> list[Path]:
    """Retorna os Parquets da pasta de entrada em ordem determinística."""
    directory = Path(parquet_dir)
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise NotADirectoryError(f"A fonte de Parquet não é um diretório: {directory}")
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".parquet")
