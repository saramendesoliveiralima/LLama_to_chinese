"""Servicos da aplicacao atual, organizados por responsabilidade."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.app_ia.dataset_builder import (
    DEFAULT_DB_PATH,
    DEFAULT_OUTPUT_FINETUNING,
    DEFAULT_OUTPUT_JSONL,
    DEFAULT_OUTPUT_SUMMARY,
    build_training_dataset,
    build_training_dataset_from_parquet,
    convert_jsonl_to_finetuning_dataset,
)
from src.app_ia.training import FineTuningConfig, FineTuningEngine


class DatasetService:
    """Orquestra a construcao do dataset e a conversao para chat."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)

    def build(
        self,
        training_dir: Path | str,
        output_jsonl: Path | str = DEFAULT_OUTPUT_JSONL,
        output_summary: Path | str = DEFAULT_OUTPUT_SUMMARY,
        output_finetuning: Path | str = DEFAULT_OUTPUT_FINETUNING,
        max_files: int | None = None,
    ) -> dict[str, Any]:
        result = build_training_dataset(
            training_dir=Path(training_dir),
            db_path=self.db_path,
            output_jsonl=Path(output_jsonl),
            output_summary=Path(output_summary),
            max_files=max_files,
        )
        result["finetuning"] = convert_jsonl_to_finetuning_dataset(
            Path(output_jsonl), Path(output_finetuning)
        )
        return result

    def build_from_parquet(
        self,
        parquet_source: Path | str | list[Path | str],
        output_jsonl: Path | str = DEFAULT_OUTPUT_JSONL,
        output_summary: Path | str = DEFAULT_OUTPUT_SUMMARY,
        output_finetuning: Path | str = DEFAULT_OUTPUT_FINETUNING,
        max_records: int | None = None,
        text_column: str = "text",
        batch_size: int = 1000,
    ) -> dict[str, Any]:
        result = build_training_dataset_from_parquet(
            parquet_source=parquet_source,
            db_path=self.db_path,
            output_jsonl=Path(output_jsonl),
            output_summary=Path(output_summary),
            max_records=max_records,
            text_column=text_column,
            batch_size=batch_size,
        )
        result["finetuning"] = convert_jsonl_to_finetuning_dataset(
            Path(output_jsonl), Path(output_finetuning), max_records=max_records
        )
        return result


class ModelTrainingService:
    """Executa fine-tuning real sobre um dataset chat."""

    def __init__(self, config: FineTuningConfig | None = None) -> None:
        self.engine = FineTuningEngine(config)

    def train(
        self,
        dataset_path: Path | str,
        checkpoint_dir: Path | str,
        initial_adapter_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        return self.engine.train(dataset_path, checkpoint_dir, initial_adapter_dir)


__all__ = ["DatasetService", "ModelTrainingService"]
