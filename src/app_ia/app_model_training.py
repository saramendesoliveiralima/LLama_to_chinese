#!/usr/bin/env python3
"""Pipeline de treinamento por reforço em etapas usando lotes ZIP.

O fluxo lê os arquivos ZIP em `assets/data_training`, extrai os arquivos `.txt`
contidos em cada um deles e executa seis rodadas sucessivas de treino:
`dt1`, `dt2`, `dt4`, `dt8`, `dt16` e `dt32`.

A pasta de trabalho é sempre limpo antes de iniciar cada rodada para evitar
poluição entre execuções. Cada rodada publica um snapshot com sufixo `snapshot`
para uso em Ollama, e ao final da sequência gera o artefato final de release
com sufixo `release`.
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
from typing import Any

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
DEFAULT_MODEL_ROOT = REPO_ROOT / "outputs" / "training_model"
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
    suffix = "snapshot" if "snapshot" in round_name.lower() else "release"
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

    release_modelfile = training_model_dir / "release" / "Modelfile.release"
    if release_modelfile.exists():
        return str(release_modelfile)

    return DEFAULT_OLLAMA_MODEL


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

    if parquet_source is not None:
        target_count = ROUND_SIZES.get(round_name, 1000)
        log_step(
            "LEITURA PARQUET",
            f"Lendo até {target_count} registros do Parquet para {round_name}",
            origem=str(parquet_source),
            offset=start_offset,
        )
        round_result = build_training_dataset_from_parquet(
            parquet_source=parquet_source,
            db_path=db_path,
            output_jsonl=dataset_jsonl,
            output_summary=dataset_summary,
            max_records=target_count,
            start_offset=start_offset,
            text_column=text_column,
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
        )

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


def finalize_release(training_model_dir: Path, snapshots: list[dict[str, Any]], model_name: str = "swpc-reinforcement-model") -> dict[str, Any]:
    release_dir = training_model_dir / "release"
    release_dir.mkdir(parents=True, exist_ok=True)

    latest_snapshot = snapshots[-1]
    release_modelfile = release_dir / "Modelfile.release"
    write_modelfile(release_modelfile, latest_snapshot["round"], model_name, source_model=latest_snapshot["modelfile"])

    release_manifest = {
        "model_name": model_name,
        "release_name": "release",
        "rounds": [snapshot["round"] for snapshot in snapshots],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_snapshot": latest_snapshot["snapshot_dir"],
        "modelfile": str(release_modelfile),
    }
    release_manifest_path = release_dir / "release_manifest.json"
    release_manifest_path.write_text(json.dumps(release_manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    log_step(
        "RELEASE GERADA",
        "Artefato final pronto para uso com Ollama",
        release_dir=str(release_dir),
        modelfile=str(release_modelfile),
        rounds=[snapshot["round"] for snapshot in snapshots],
    )

    return {
        "release_dir": str(release_dir),
        "modelfile": str(release_modelfile),
        "manifest": str(release_manifest_path),
        "snapshots_used": [snapshot["round"] for snapshot in snapshots],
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
    (training_model_dir / "release").mkdir(parents=True, exist_ok=True)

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

    release_result = finalize_release(training_model_dir, snapshots, model_name)
    log_step(
        "PIPELINE CONCLUÍDO",
        "Treinamento por reforço finalizado com sucesso",
        rodadas_executadas=selected_rounds,
        snapshots=len(snapshots),
        release=str(release_result["modelfile"]),
    )
    return {
        "source_dir": str(source_dir),
        "source_parquet": str(source_parquet) if source_parquet is not None else None,
        "training_model_dir": str(training_model_dir),
        "rounds_processed": selected_rounds,
        "snapshots": snapshots,
        "release": release_result,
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
    )

    print("\n=== RESUMO FINAL ===")
    origin_info = result["source_parquet"] or result["source_dir"]
    print(f"Origem: {origin_info}")
    print(f"Modelo de treinamento: {result['training_model_dir']}")
    print(f"Rodadas executadas: {', '.join(result['rounds_processed'])}")

    for snapshot in result["snapshots"]:
        print(f"Snapshot {snapshot['round']}: {snapshot['modelfile']}")

    print(f"Release: {result['release']['modelfile']}")


if __name__ == "__main__":
    main()
