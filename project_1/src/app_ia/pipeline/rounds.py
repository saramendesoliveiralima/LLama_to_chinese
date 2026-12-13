"""Execução individual de rodadas ZIP ou Parquet e publicação de snapshots."""

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.app_ia.dataset_builder import (
    DEFAULT_DB_PATH,
    build_training_dataset,
    build_training_dataset_from_parquet,
    convert_jsonl_to_finetuning_dataset,
    convert_jsonl_to_parquet,
)
from src.app_ia.pipeline.common import (
    build_progress_callback,
    clean_work_dir,
    cleanup_round_staging,
    extract_txt_from_zip,
    log_step,
    write_modelfile,
)
from src.app_ia.pipeline.config import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_OLLAMA_MODEL,
    ROUND_SIZES,
)
from src.app_ia.services import ModelTrainingService
from src.app_ia.training import FineTuningConfig


def train_round(
    round_name: str,
    zip_path: Path | None = None,
    training_model_dir: Path = DEFAULT_MODEL_ROOT,
    db_path: Path = DEFAULT_DB_PATH,
    model_name: str = "swpc-reinforcement-model",
    source_model: str | None = None,
    train_model: bool = False,
    fine_tuning_config: FineTuningConfig | None = None,
    initial_adapter_dir: Path | None = None,
    parquet_source: Path | str | list[Path | str] | None = None,
    start_offset: int = 0,
    text_column: str = "text",
    keep_work_artifacts: bool = False,
    export_parquet: bool = False,
    parquet_compression: str = "snappy",
) -> dict[str, Any]:
    work_dir = training_model_dir / "work"
    origin_desc = str(parquet_source) if parquet_source is not None else str(zip_path)
    log_step(
        "RODADA INICIADA",
        f"Preparando ambiente para {round_name}",
        origem=origin_desc,
        target_dir=str(work_dir),
    )
    if not (training_model_dir / "snapshots").exists():
        (training_model_dir / "snapshots").mkdir(parents=True, exist_ok=True)

    if round_name == next(iter(ROUND_SIZES.keys())):
        clean_work_dir(work_dir)
    else:
        work_dir.mkdir(parents=True, exist_ok=True)

    dataset_jsonl = work_dir / f"{round_name}_dataset.jsonl"
    dataset_summary = work_dir / f"{round_name}_summary.json"
    progress_callback = build_progress_callback()

    extracted_dir: Path | None = None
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
        log_step(
            "EXTRAÇÃO ZIP",
            f"Lendo arquivos do lote {round_name}",
            zip=str(zip_path),
            destino=str(extracted_dir),
        )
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
        log_step(
            "TREINAMENTO",
            f"Processando {round_name} com {extracted_count} textos",
            dataset_target=str(dataset_jsonl),
        )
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
    snapshot_dataset = snapshot_dir / dataset_jsonl.name
    snapshot_summary = snapshot_dir / dataset_summary.name
    finetuning_target = snapshot_dir / finetuning_jsonl.name

    if keep_work_artifacts:
        shutil.copy2(dataset_jsonl, snapshot_dataset)
        shutil.copy2(dataset_summary, snapshot_summary)
        shutil.copy2(finetuning_jsonl, finetuning_target)
    else:
        # Move os artefatos de staging diretamente para o snapshot definitivo, eliminando duplicações
        shutil.move(str(dataset_jsonl), str(snapshot_dataset))
        shutil.move(str(dataset_summary), str(snapshot_summary))
        shutil.move(str(finetuning_jsonl), str(finetuning_target))
        cleanup_round_staging(
            work_dir=work_dir,
            round_name=round_name,
            extracted_dir=extracted_dir,
        )
        log_step(
            "LIMPEZA DE STAGING",
            f"Artefatos consolidados no snapshot {round_name}. Arquivos temporários de work descartados.",
            economia="Duplicações e arquivos de extração em work eliminados",
        )

    parquet_artifacts: dict[str, str] = {}
    if export_parquet:
        dataset_pq = snapshot_dir / f"{round_name}_dataset.parquet"
        finetuning_pq = snapshot_dir / f"{round_name}_finetuning.parquet"
        convert_jsonl_to_parquet(snapshot_dataset, dataset_pq, compression=parquet_compression)
        convert_jsonl_to_parquet(finetuning_target, finetuning_pq, compression=parquet_compression)
        parquet_artifacts = {
            "dataset_parquet": str(dataset_pq),
            "finetuning_parquet": str(finetuning_pq),
        }
        log_step(
            "EXPORTAÇÃO PARQUET",
            f"Datasets da rodada {round_name} exportados em Parquet com compressão {parquet_compression}",
            dataset_parquet=str(dataset_pq),
            finetuning_parquet=str(finetuning_pq),
        )

    training_result: dict[str, Any] = {"status": "prepared"}
    if train_model:
        checkpoint_dir = snapshot_dir / "checkpoint"
        training_config = fine_tuning_config or FineTuningConfig(
            base_model=source_model or FineTuningConfig().base_model
        )
        training_result = ModelTrainingService(training_config).train(
            finetuning_target,
            checkpoint_dir,
            initial_adapter_dir,
        )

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
            "dataset_jsonl": str(snapshot_dataset),
            "summary": str(snapshot_summary),
            "finetuning_jsonl": str(finetuning_target),
            **parquet_artifacts,
        },
        "training": training_result,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    metadata_path = snapshot_dir / f"{round_name}_snapshot_manifest.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    modelfile_path = snapshot_dir / f"Modelfile.{round_name}.snapshot"
    write_modelfile(
        modelfile_path,
        round_name,
        model_name,
        source_model=source_model or DEFAULT_OLLAMA_MODEL,
    )

    log_step(
        "SNAPSHOT PUBLICADO",
        f"Snapshot da rodada {round_name} foi gerado com sucesso",
        snapshot_dir=str(snapshot_dir),
        modelfile=str(modelfile_path),
        dataset_jsonl=str(snapshot_dataset),
    )
    result_dict: dict[str, Any] = {
        "round": round_name,
        "source_type": "parquet" if parquet_source is not None else "zip",
        "zip_file": str(zip_path) if zip_path is not None else None,
        "source_file": source_desc,
        "extracted_files": extracted_count,
        "snapshot_dir": str(snapshot_dir),
        "modelfile": str(modelfile_path),
        "manifest": str(metadata_path),
        "dataset_jsonl": str(snapshot_dataset),
        "summary": str(snapshot_summary),
        "finetuning_jsonl": str(finetuning_target),
        "training": training_result,
        "metadata": metadata,
    }
    if export_parquet:
        result_dict["dataset_parquet"] = str(snapshot_dir / f"{round_name}_dataset.parquet")
        result_dict["finetuning_parquet"] = str(snapshot_dir / f"{round_name}_finetuning.parquet")
    return result_dict
