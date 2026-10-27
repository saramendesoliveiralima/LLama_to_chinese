"""Pipeline incremental de preparação, treinamento e publicação de modelos."""

from src.app_ia.pipeline.cli import main, parse_args
from src.app_ia.pipeline.common import (
    build_ollama_modelfile,
    build_progress_callback,
    clean_work_dir,
    cleanup_round_staging,
    discover_parquet_files,
    ensure_round_zip,
    extract_txt_from_zip,
    log_step,
    resolve_round_source_model,
    write_modelfile,
)
from src.app_ia.pipeline.config import (
    DEFAULT_DATA_TRAINING_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_ROOT,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PARQUET_DIR,
    MODEL_CATALOG_NAME,
    ROUND_SIZES,
)
from src.app_ia.pipeline.publishing import finalize_final, finalize_release
from src.app_ia.pipeline.rounds import train_round
from src.app_ia.pipeline.runner import run_training_pipeline

__all__ = [
    "DEFAULT_DATA_TRAINING_DIR",
    "DEFAULT_DB_PATH",
    "DEFAULT_MODEL_ROOT",
    "DEFAULT_OLLAMA_MODEL",
    "DEFAULT_PARQUET_DIR",
    "MODEL_CATALOG_NAME",
    "ROUND_SIZES",
    "build_ollama_modelfile",
    "build_progress_callback",
    "clean_work_dir",
    "cleanup_round_staging",
    "discover_parquet_files",
    "ensure_round_zip",
    "extract_txt_from_zip",
    "finalize_final",
    "finalize_release",
    "log_step",
    "main",
    "parse_args",
    "resolve_round_source_model",
    "run_training_pipeline",
    "train_round",
    "write_modelfile",
]
