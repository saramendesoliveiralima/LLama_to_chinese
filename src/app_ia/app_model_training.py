#!/usr/bin/env python3
"""Pipeline incremental de preparação e publicação de modelos para Ollama.

O pipeline recebe diretórios de origem e saída, o banco SQLite SWPC, as rodadas
a executar e as opções de fine-tuning. Por padrão, processa os ZIPs `dt1`,
`dt2`, `dt4`, `dt8`, `dt16` e `dt32` de `assets/data_training`, usando
`assets/data/swpc_bnf_db.sqlite`. Se a execução começar pela rodada `dt1`,
limpa todo o diretório de saída antes de iniciar; em qualquer execução, zera
`ia_llama_models.txt`, o catálogo dos modelos publicados naquela execução.

Em cada rodada, verifica e extrai do ZIP somente os arquivos `.txt` (ou lê a
fonte Parquet informada), prepara os textos e usa o banco SWPC para gerar o
dataset JSONL, métricas e dados no formato de fine-tuning. Esses artefatos são
copiados para `snapshots/<rodada>_snapshot/` junto com um manifesto e um
Modelfile. Por padrão, a etapa prepara os dados sem treinar pesos; com
`--train-model`, executa o fine-tuning via Transformers e grava o checkpoint
dentro do snapshot. Cada snapshot publicado é registrado no catálogo.

Depois das rodadas selecionadas, publica `RELEASE_1` apontando para o snapshot
mais recente. Quando usa o diretório padrão de ZIPs, também processa em ordem
os Parquets encontrados em `assets/parquet`: cada arquivo gera um snapshot
incremental e a próxima release (`RELEASE_2`, `RELEASE_3` e assim por diante),
baseada na release anterior. Uma fonte passada explicitamente por
`--source-parquet` é processada como fonte direta, sem descoberta automática
adicional de Parquets.

Ao concluir, gera `final/FINAL/`, apontando para a release mais recente, e seu
manifesto. O catálogo `ia_llama_models.txt` fica em `training_model_dir` e
recebe, na ordem de publicação, uma linha com o nome de cada snapshot, release
e `FINAL`; a aplicação de simulação usa essa lista para selecionar os modelos.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app_ia.app_training_dataset import (
    DEFAULT_DB_PATH,
    prepare_training_workspace,
    build_training_dataset,
    build_training_dataset_from_parquet,
    convert_jsonl_to_finetuning_dataset,
)
from src.app_ia.training import FineTuningConfig
from src.app_ia.services import ModelTrainingService

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_TRAINING_DIR = REPO_ROOT / "assets" / "data_training"
DEFAULT_PARQUET_DIR = REPO_ROOT / "assets" / "parquet"
DEFAULT_MODEL_ROOT = REPO_ROOT / "outputs" / "training_model"
MODEL_CATALOG_NAME = "ia_llama_models.txt"
ROUND_SIZES = OrderedDict(
    [
        ("dt1", 1000),
        ("dt2", 2000),
        ("dt4", 4000),
        ("dt8", 8000),
        ("dt16", 16000),
        ("dt32", 32000),
    ]
)
DEFAULT_OLLAMA_MODEL = "llama3:8b"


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


def ensure_round_zip(round_name: str, source_dir: Path) -> Path:
    zip_path = source_dir / f"{round_name}.zip"
    if not zip_path.exists():
        raise FileNotFoundError(f"Arquivo ZIP não encontrado para {round_name}: {zip_path}")
    return zip_path


def extract_txt_from_zip(zip_path: Path, destination_dir: Path) -> list[Path]:
    destination_dir.mkdir(parents=True, exist_ok=True)
    extracted_files: list[Path] = []

    with zipfile.ZipFile(zip_path, "r") as archive:
        members = sorted(
            archive.infolist(),
            key=lambda item: item.filename,
        )

        for member in members:
            if member.is_dir():
                continue
            if not member.filename.lower().endswith(".txt"):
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
    suffix = "final" if normalized_round == "final" else ("snapshot" if "snapshot" in normalized_round else "release")
    return (
        f"FROM {from_model}\n"
        "TEMPLATE \"\"\"\n"
        "{{ .Prompt }}\n"
        "\"\"\"\n"
        f"SYSTEM \"Modelo treinado por reforço em rodadas para {model_name}. Versão {suffix} do ciclo {round_name}.\"\n"
        "PARAMETER temperature 0.1\n"
        "PARAMETER top_k 40\n"
        "PARAMETER top_p 0.9\n"
    )


def write_modelfile(model_path: Path, round_name: str, model_name: str, source_model: str | None = None) -> Path:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    modelfile_content = build_ollama_modelfile(round_name, model_name, source_model)
    model_path.write_text(modelfile_content, encoding="utf-8")
    return model_path


def resolve_round_source_model(training_model_dir: Path, round_name: str) -> str:
    """Resolve o modelo base para a rodada atual usando o snapshot anterior quando existir."""
    round_order = list(ROUND_SIZES.keys())
    if round_name == round_order[0]:
        return DEFAULT_OLLAMA_MODEL

    previous_round = round_order[round_order.index(round_name) - 1]
    previous_snapshot_dir = training_model_dir / "snapshots" / f"{previous_round}_snapshot"
    previous_modelfile = previous_snapshot_dir / f"Modelfile.{previous_round}.snapshot"

    if previous_modelfile.exists():
        return str(previous_modelfile)

    release_candidates = sorted((training_model_dir / "releases").glob("RELEASE_*/Modelfile.*"))
    if release_candidates:
        return str(release_candidates[-1])

    release_modelfile = training_model_dir / "release" / "Modelfile.release"
    if release_modelfile.exists():
        return str(release_modelfile)

    return DEFAULT_OLLAMA_MODEL


def discover_parquet_files(parquet_dir: Path | str = DEFAULT_PARQUET_DIR) -> list[Path]:
    """Retorna os Parquets da pasta de entrada em ordem determinística."""
    directory = Path(parquet_dir)
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise NotADirectoryError(f"A fonte de Parquet não é um diretório: {directory}")
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() == ".parquet")


def train_round(
    round_name: str,
    zip_path: Path | None = None,
    training_model_dir: Path = DEFAULT_MODEL_ROOT,
    db_path: Path = DEFAULT_DB_PATH,
    model_name: str = "swpc-reinforcement-model",
    source_model: str | None = None,
    train_model: bool = False,
    fine_tuning_config: FineTuningConfig | None = None,
    parquet_source: Path | str | list[Path | str] | None = None,
    start_offset: int = 0,
    text_column: str = "text",
) -> dict[str, Any]:
    work_dir = training_model_dir / "work"
    origin_desc = str(parquet_source) if parquet_source is not None else str(zip_path)
    log_step("RODADA INICIADA", f"Preparando ambiente para {round_name}", origem=origin_desc, target_dir=str(work_dir))
    if not (training_model_dir / "snapshots").exists():
        (training_model_dir / "snapshots").mkdir(parents=True, exist_ok=True)

    if round_name == next(iter(ROUND_SIZES.keys())):
        clean_work_dir(work_dir)
    else:
        work_dir.mkdir(parents=True, exist_ok=True)

    dataset_jsonl = work_dir / f"{round_name}_dataset.jsonl"
    dataset_summary = work_dir / f"{round_name}_summary.json"
    progress_callback = build_progress_callback()

    if parquet_source is not None:
        target_count = None if round_name.startswith("parquet_") else ROUND_SIZES.get(round_name, 1000)
        log_step(
            "LEITURA PARQUET",
            f"Lendo {'todos os' if target_count is None else f'até {target_count}'} registros do Parquet para {round_name}",
            origem=str(parquet_source),
            offset=start_offset,
        )
        log_step(
            "TREINAMENTO",
            f"Processando {round_name} com dados Parquet",
            dataset_target=str(dataset_jsonl),
        )
        round_result = build_training_dataset_from_parquet(
            parquet_source=parquet_source,
            db_path=db_path,
            output_jsonl=dataset_jsonl,
            output_summary=dataset_summary,
            max_records=target_count,
            start_offset=start_offset,
            text_column=text_column,
            progress_callback=progress_callback,
        )
        extracted_count = round_result["dataset_records"]
    else:
        if zip_path is None:
            raise ValueError("É necessário informar zip_path ou parquet_source para a rodada de treino")
        extracted_dir = work_dir / round_name
        log_step("EXTRAÇÃO ZIP", f"Lendo arquivos do lote {round_name}", zip=str(zip_path), destino=str(extracted_dir))
        extracted_files = extract_txt_from_zip(zip_path, extracted_dir)
        if not extracted_files:
            raise ValueError(f"Nenhum arquivo .txt encontrado em {zip_path}")
        extracted_count = len(extracted_files)

        log_step(
            "ARQUIVOS EXTRAÍDOS",
            f"Arquivos TXT prontos para treinamento em {round_name}",
            arquivos_extraidos=extracted_count,
            pasta=str(extracted_dir),
        )

        log_step("TREINAMENTO", f"Processando {round_name} com {extracted_count} textos", dataset_target=str(dataset_jsonl))
        round_result = build_training_dataset(
            training_dir=extracted_dir,
            db_path=db_path,
            output_jsonl=dataset_jsonl,
            output_summary=dataset_summary,
            max_files=ROUND_SIZES.get(round_name, extracted_count),
            progress_callback=progress_callback,
        )
    if extracted_count:
        progress_callback(extracted_count, extracted_count)
        print()

    aggregate = round_result["aggregate_summary"]
    log_step(
        "MÉTRICAS DO DATASET",
        f"Resumo da rodada {round_name}",
        arquivos_processados=aggregate["files_processed"],
        total_chars=aggregate["total_chars"],
        total_chinese_tokens=aggregate["total_chinese_tokens"],
        total_swpc_mapped_tokens=aggregate["total_swpc_mapped_tokens"],
        dataset_records=round_result["dataset_records"],
    )

    finetuning_jsonl = work_dir / f"{round_name}_finetuning.jsonl"
    convert_jsonl_to_finetuning_dataset(dataset_jsonl, finetuning_jsonl)

    snapshot_dir = training_model_dir / "snapshots" / f"{round_name}_snapshot"
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    for artifact in (dataset_jsonl, dataset_summary):
        target = snapshot_dir / artifact.name
        shutil.copy2(artifact, target)

    finetuning_target = snapshot_dir / finetuning_jsonl.name
    shutil.copy2(finetuning_jsonl, finetuning_target)
    training_result: dict[str, Any] = {"status": "prepared"}
    if train_model:
        checkpoint_dir = snapshot_dir / "checkpoint"
        training_config = fine_tuning_config or FineTuningConfig(base_model=source_model or FineTuningConfig().base_model)
        training_result = ModelTrainingService(training_config).train(finetuning_target, checkpoint_dir)

    source_desc = str(parquet_source) if parquet_source is not None else str(zip_path)
    metadata = {
        "round": round_name,
        "source_type": "parquet" if parquet_source is not None else "zip",
        "source_file": source_desc,
        "zip_file": str(zip_path) if zip_path is not None else None,
        "files_processed": round_result["aggregate_summary"]["files_processed"],
        "dataset_records": round_result["dataset_records"],
        "model_name": model_name,
        "snapshot_name": f"{round_name}_snapshot",
        "base_model": source_model or DEFAULT_OLLAMA_MODEL,
        "artifacts": {
            "dataset_jsonl": str(snapshot_dir / dataset_jsonl.name),
            "summary": str(snapshot_dir / dataset_summary.name),
            "finetuning_jsonl": str(finetuning_target),
        },
        "training": training_result,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path = snapshot_dir / f"{round_name}_snapshot_manifest.json"
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    modelfile_path = snapshot_dir / f"Modelfile.{round_name}.snapshot"
    write_modelfile(modelfile_path, round_name, model_name, source_model=source_model or DEFAULT_OLLAMA_MODEL)

    log_step(
        "SNAPSHOT PUBLICADO",
        f"Snapshot da rodada {round_name} foi gerado com sucesso",
        snapshot_dir=str(snapshot_dir),
        modelfile=str(modelfile_path),
        dataset_jsonl=str(snapshot_dir / dataset_jsonl.name),
    )

    return {
        "round": round_name,
        "source_type": "parquet" if parquet_source is not None else "zip",
        "zip_file": str(zip_path) if zip_path is not None else None,
        "source_file": source_desc,
        "extracted_files": extracted_count,
        "snapshot_dir": str(snapshot_dir),
        "modelfile": str(modelfile_path),
        "dataset_jsonl": str(snapshot_dir / dataset_jsonl.name),
        "summary": str(snapshot_dir / dataset_summary.name),
        "finetuning_jsonl": str(finetuning_target),
        "training": training_result,
        "metadata": metadata,
    }


def finalize_release(
    training_model_dir: Path,
    snapshots: list[dict[str, Any]],
    model_name: str = "swpc-reinforcement-model",
    release_number: int = 1,
    previous_release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not snapshots:
        raise ValueError("Não é possível gerar uma release sem snapshots")

    release_name = f"RELEASE_{release_number}"
    release_dir = training_model_dir / "releases" / release_name
    release_dir.mkdir(parents=True, exist_ok=True)

    latest_snapshot = snapshots[-1]
    release_modelfile = release_dir / f"Modelfile.{release_name}"
    write_modelfile(release_modelfile, latest_snapshot["round"], model_name, source_model=latest_snapshot["modelfile"])

    release_manifest = {
        "model_name": model_name,
        "release_name": release_name,
        "release_number": release_number,
        "rounds": [snapshot["round"] for snapshot in snapshots],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_snapshot": latest_snapshot["snapshot_dir"],
        "modelfile": str(release_modelfile),
        "previous_release": previous_release,
    }
    release_manifest_path = release_dir / f"{release_name}_manifest.json"
    release_manifest_path.write_text(json.dumps(release_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    # Mantém os nomes usados pelo pipeline anterior para consumidores legados.
    (release_dir / "Modelfile.release").write_text(
        release_modelfile.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (release_dir / "release_manifest.json").write_text(
        release_manifest_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    log_step(
        "RELEASE GERADA",
        f"Artefato {release_name} pronto para uso com Ollama",
        release_dir=str(release_dir),
        modelfile=str(release_modelfile),
        rounds=[snapshot["round"] for snapshot in snapshots],
    )

    return {
        "release_dir": str(release_dir),
        "modelfile": str(release_modelfile),
        "manifest": str(release_manifest_path),
        "snapshots_used": [snapshot["round"] for snapshot in snapshots],
        "release_name": release_name,
        "release_number": release_number,
    }


def finalize_final(
    training_model_dir: Path,
    latest_release: dict[str, Any],
    model_name: str = "swpc-reinforcement-model",
    releases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Publica o modelo acumulado após o último arquivo Parquet."""
    final_dir = training_model_dir / "final" / "FINAL"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_modelfile = final_dir / "Modelfile.FINAL"
    write_modelfile(
        final_modelfile,
        "FINAL",
        model_name,
        source_model=latest_release["modelfile"],
    )
    final_manifest = {
        "model_name": model_name,
        "name": "FINAL",
        "base_release": latest_release["release_name"],
        "releases": [release["release_name"] for release in (releases or [latest_release])],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "modelfile": str(final_modelfile),
    }
    manifest_path = final_dir / "FINAL_manifest.json"
    manifest_path.write_text(json.dumps(final_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "name": "FINAL",
        "final_dir": str(final_dir),
        "modelfile": str(final_modelfile),
        "manifest": str(manifest_path),
    }


def run_training_pipeline(
    source_dir: Path = DEFAULT_DATA_TRAINING_DIR,
    training_model_dir: Path = DEFAULT_MODEL_ROOT,
    db_path: Path = DEFAULT_DB_PATH,
    rounds: list[str] | None = None,
    model_name: str = "swpc-reinforcement-model",
    train_model: bool = False,
    fine_tuning_config: FineTuningConfig | None = None,
    source_parquet: Path | str | None = None,
    parquet_text_column: str = "text",
    parquet_dir: Path | str | None = None,
) -> dict[str, Any]:
    selected_rounds = list(rounds) if rounds else list(ROUND_SIZES.keys())
    origin_display = str(source_parquet) if source_parquet is not None else str(source_dir)
    log_step(
        "PIPELINE INICIADO",
        "Preparando execução do treinamento por reforço",
        source=origin_display,
        output_dir=str(training_model_dir),
        rodadas=selected_rounds,
    )

    training_model_dir.mkdir(parents=True, exist_ok=True)
    if selected_rounds and selected_rounds[0] == next(iter(ROUND_SIZES.keys())):
        prepare_training_workspace(training_model_dir)
    (training_model_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    (training_model_dir / "releases").mkdir(parents=True, exist_ok=True)
    model_catalog = training_model_dir / MODEL_CATALOG_NAME
    model_catalog.write_text("", encoding="utf-8")

    snapshots: list[dict[str, Any]] = []
    for round_name in selected_rounds:
        source_model = resolve_round_source_model(training_model_dir, round_name)
        if source_parquet is not None:
            log_step(
                "RODADA SELECIONADA",
                f"Iniciando processamento da rodada {round_name} a partir de Parquet com base em {source_model}",
                origem=str(source_parquet),
                source_model=source_model,
            )
            result = train_round(
                round_name=round_name,
                zip_path=None,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name=model_name,
                source_model=source_model,
                train_model=train_model,
                fine_tuning_config=fine_tuning_config,
                parquet_source=source_parquet,
                text_column=parquet_text_column,
            )
        else:
            zip_path = ensure_round_zip(round_name, source_dir)
            log_step(
                "RODADA SELECIONADA",
                f"Iniciando processamento da rodada {round_name} com base em {source_model}",
                zip=str(zip_path),
                source_model=source_model,
            )
            result = train_round(
                round_name=round_name,
                zip_path=zip_path,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name=model_name,
                source_model=source_model,
                train_model=train_model,
                fine_tuning_config=fine_tuning_config,
            )
        snapshots.append(result)
        with model_catalog.open("a", encoding="utf-8") as catalog_file:
            catalog_file.write(f"{result['round']}_snapshot\n")

    # Uma fonte explícita preserva o modo de rodada única; a descoberta
    # automática é reservada à pasta assets/parquet.
    default_source_dir = Path(source_dir).resolve() == DEFAULT_DATA_TRAINING_DIR.resolve()
    automatic_parquet_dir = Path(parquet_dir) if parquet_dir is not None else (
        DEFAULT_PARQUET_DIR if default_source_dir else None
    )
    parquet_files = (
        []
        if source_parquet is not None or automatic_parquet_dir is None
        else discover_parquet_files(automatic_parquet_dir)
    )
    releases: list[dict[str, Any]] = []
    release_result = finalize_release(training_model_dir, snapshots, model_name, release_number=1)
    releases.append(release_result)
    with model_catalog.open("a", encoding="utf-8") as catalog_file:
        catalog_file.write(f"{release_result['release_name']}\n")

    for index, parquet_file in enumerate(parquet_files, start=2):
        parquet_round = f"parquet_{index - 1:02d}"
        source_model = releases[-1]["modelfile"]
        result = train_round(
            round_name=parquet_round,
            training_model_dir=training_model_dir,
            db_path=db_path,
            model_name=model_name,
            source_model=source_model,
            train_model=train_model,
            fine_tuning_config=fine_tuning_config,
            parquet_source=parquet_file,
            text_column=parquet_text_column,
        )
        snapshots.append(result)
        with model_catalog.open("a", encoding="utf-8") as catalog_file:
            catalog_file.write(f"{result['round']}_snapshot\n")
        release_result = finalize_release(
            training_model_dir,
            snapshots,
            model_name,
            release_number=index,
            previous_release=releases[-1],
        )
        releases.append(release_result)
        with model_catalog.open("a", encoding="utf-8") as catalog_file:
            catalog_file.write(f"{release_result['release_name']}\n")

    final_result = finalize_final(training_model_dir, releases[-1], model_name, releases)
    with model_catalog.open("a", encoding="utf-8") as catalog_file:
        catalog_file.write(f"{final_result['name']}\n")
    log_step(
        "PIPELINE CONCLUÍDO",
        "Treinamento por reforço finalizado com sucesso",
        rodadas_executadas=selected_rounds,
        snapshots=len(snapshots),
        releases=[release["release_name"] for release in releases],
        final=str(final_result["modelfile"]),
    )
    return {
        "source_dir": str(source_dir),
        "source_parquet": str(source_parquet) if source_parquet is not None else None,
        "training_model_dir": str(training_model_dir),
        "rounds_processed": selected_rounds,
        "snapshots": snapshots,
        "release": release_result,
        "releases": releases,
        "parquet_files": [str(path) for path in parquet_files],
        "final": final_result,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Treina em seis rodadas por reforço a partir dos ZIPs em assets/data_training e publica snapshots e release para Ollama."
    )
    parser.add_argument(
        "--source-parquet",
        type=Path,
        default=None,
        help="Caminho para arquivo Parquet ou diretório com arquivos Parquet de treino.",
    )
    parser.add_argument(
        "--parquet-dir",
        type=Path,
        default=DEFAULT_PARQUET_DIR,
        help="Pasta cujos arquivos .parquet serão processados sequencialmente após a RELEASE_1.",
    )
    parser.add_argument(
        "--parquet-text-column",
        type=str,
        default="text",
        help="Nome da coluna de texto no arquivo Parquet (padrão: 'text').",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_DATA_TRAINING_DIR,
        help="Diretório contendo os ZIPs dt1.zip, dt2.zip, ... dt32.zip.",
    )
    parser.add_argument(
        "--training-model-dir",
        type=Path,
        default=DEFAULT_MODEL_ROOT,
        help="Diretório da modelagem de treinamento. A pasta de trabalho é limpa antes de cada rodada.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Banco SQLite usado para mapeamento SWPC.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="swpc-reinforcement-model",
        help="Nome base do modelo para os artefatos de snapshot e release.",
    )
    parser.add_argument(
        "--rounds",
        nargs="*",
        choices=list(ROUND_SIZES.keys()),
        default=list(ROUND_SIZES.keys()),
        help="Rodadas a executar: dt1 dt2 dt4 dt8 dt16 dt32.",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Executa fine-tuning real com Transformers em cada rodada (requer modelo e recursos locais).",
    )
    parser.add_argument(
        "--base-model",
        default=FineTuningConfig().base_model,
        help="Modelo Hugging Face usado no fine-tuning real.",
    )
    parser.add_argument("--epochs", type=float, default=1.0, help="Numero de epocas do fine-tuning.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_training_pipeline(
        source_dir=args.source_dir,
        training_model_dir=args.training_model_dir,
        db_path=args.db_path,
        model_name=args.model_name,
        rounds=args.rounds,
        train_model=args.train_model,
        fine_tuning_config=FineTuningConfig(base_model=args.base_model, epochs=args.epochs),
        source_parquet=args.source_parquet,
        parquet_text_column=args.parquet_text_column,
        parquet_dir=args.parquet_dir,
    )

    print("\n=== RESUMO FINAL ===")
    origin_info = result["source_parquet"] or result["source_dir"]
    print(f"Origem: {origin_info}")
    print(f"Modelo de treinamento: {result['training_model_dir']}")
    print(f"Rodadas executadas: {', '.join(result['rounds_processed'])}")

    for snapshot in result["snapshots"]:
        print(f"Snapshot {snapshot['round']}: {snapshot['modelfile']}")

    for release in result["releases"]:
        print(f"{release['release_name']}: {release['modelfile']}")
    print(f"FINAL: {result['final']['modelfile']}")


if __name__ == "__main__":
    main()
