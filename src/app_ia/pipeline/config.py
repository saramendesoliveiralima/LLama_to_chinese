"""Configuração compartilhada pelo pipeline de treinamento."""

from collections import OrderedDict
from pathlib import Path

from src.app_ia.dataset_builder import DEFAULT_DB_PATH
from src.asset_directories import (
    ASSETS_DIR_NAME,
    DATA_TRAINING_DIR_NAME,
    PARQUET_DIR_NAME,
)
from src.output_directories import OUTPUTS_DIR_NAME, TRAINING_MODEL_DIR_NAME

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_TRAINING_DIR = REPO_ROOT / ASSETS_DIR_NAME / DATA_TRAINING_DIR_NAME
DEFAULT_PARQUET_DIR = REPO_ROOT / ASSETS_DIR_NAME / PARQUET_DIR_NAME
DEFAULT_MODEL_ROOT = REPO_ROOT / OUTPUTS_DIR_NAME / TRAINING_MODEL_DIR_NAME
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
