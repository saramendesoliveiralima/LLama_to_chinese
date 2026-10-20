"""Interface de linha de comando para executar o pipeline de treinamento."""

import argparse
from pathlib import Path

from src.app_ia.pipeline.config import (
    DEFAULT_DATA_TRAINING_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_ROOT,
    DEFAULT_PARQUET_DIR,
    ROUND_SIZES,
)
from src.app_ia.pipeline.runner import run_training_pipeline
from src.app_ia.training import FineTuningConfig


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

