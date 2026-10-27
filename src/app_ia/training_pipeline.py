#!/usr/bin/env python3
"""API pública para configurar e executar o pipeline de treinamento."""

from src.app_ia.pipeline import (
    DEFAULT_DATA_TRAINING_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_ROOT,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PARQUET_DIR,
    MODEL_CATALOG_NAME,
    ROUND_SIZES,
    build_ollama_modelfile,
    build_progress_callback,
    clean_work_dir,
    cleanup_round_staging,
    discover_parquet_files,
    ensure_round_zip,
    extract_txt_from_zip,
    finalize_final,
    finalize_release,
    log_step,
    main,
    parse_args,
    resolve_round_source_model,
    run_training_pipeline,
    train_round,
    write_modelfile,
)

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

if __name__ == "__main__":
    main()
