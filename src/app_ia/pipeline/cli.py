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
        description="Prepara datasets e executa fine-tuning supervisionado LoRA/QLoRA em rodadas, publicando snapshots e releases."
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
        help="Diretório contendo os ZIPs dt1.zip, dt2.zip, ... dt5.zip.",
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
        help="Rodadas a executar: dt1 dt2 dt3 dt4 dt5.",
    )
    parser.add_argument(
        "--train-model",
        action="store_true",
        help="Executa fine-tuning supervisionado cumulativo com Transformers em cada rodada.",
    )
    parser.add_argument(
        "--publish-ollama",
        action="store_true",
        help="Publica cada snapshot treinado no Ollama e cria aliases separados para RELEASEs e FINAL (requer --train-model).",
    )
    parser.add_argument(
        "--ollama-timeout",
        type=int,
        default=1800,
        help="Tempo máximo em segundos para registrar modelos no Ollama (padrão: 1800).",
    )
    parser.add_argument(
        "--base-model",
        default=FineTuningConfig().base_model,
        help="Modelo Hugging Face usado no fine-tuning real.",
    )
    parser.add_argument("--epochs", type=float, default=1.0, help="Numero de epocas do fine-tuning.")
    parser.add_argument(
        "--finetuning-method",
        choices=("lora", "qlora"),
        default="lora",
        help="Método de fine-tuning: LoRA (padrão) ou QLoRA em 4 bits (requer CUDA).",
    )
    parser.add_argument("--lora-rank", type=int, default=8, help="Rank do adaptador LoRA.")
    parser.add_argument("--lora-alpha", type=int, default=16, help="Alpha do adaptador LoRA.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="Dropout do adaptador LoRA.")
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        default=list(FineTuningConfig().lora_target_modules),
        help="Módulos do modelo aos quais aplicar LoRA.",
    )
    parser.add_argument(
        "--training-precision",
        choices=("auto", "fp32", "fp16", "bf16"),
        default="auto",
        help="Precisão numérica; auto seleciona bf16/fp16 na GPU ou fp32 na CPU.",
    )
    parser.add_argument(
        "--eval-split-ratio",
        type=float,
        default=FineTuningConfig().eval_split_ratio,
        help="Fração determinística do dataset reservada para validação (padrão: 0.1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=FineTuningConfig().seed,
        help="Seed para divisão treino/validação e treinamento.",
    )
    parser.add_argument(
        "--no-gradient-checkpointing",
        action="store_true",
        help="Desativa gradient checkpointing (usa mais memória, mas pode acelerar o treino).",
    )
    parser.add_argument(
        "--keep-work-artifacts",
        action="store_true",
        help="Mantém artefatos intermediários e extrações na pasta work (por padrão, os temporários são descartados para economizar espaço em disco).",
    )
    parser.add_argument(
        "--export-parquet",
        action="store_true",
        help="Exporta cópias comprimidas em formato Parquet dos datasets de cada rodada.",
    )
    parser.add_argument(
        "--parquet-compression",
        choices=("snappy", "zstd", "gzip"),
        default="snappy",
        help="Algoritmo de compressão para exportação Parquet (padrão: 'snappy').",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.publish_ollama and not args.train_model:
        raise SystemExit("--publish-ollama requer --train-model.")
    if args.ollama_timeout <= 0:
        raise SystemExit("--ollama-timeout deve ser maior que zero.")
    result = run_training_pipeline(
        source_dir=args.source_dir,
        training_model_dir=args.training_model_dir,
        db_path=args.db_path,
        model_name=args.model_name,
        rounds=args.rounds,
        train_model=args.train_model,
        fine_tuning_config=FineTuningConfig(
            base_model=args.base_model,
            epochs=args.epochs,
            method=args.finetuning_method,
            precision=args.training_precision,
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            lora_target_modules=tuple(args.lora_target_modules),
            gradient_checkpointing=not args.no_gradient_checkpointing,
            eval_split_ratio=args.eval_split_ratio,
            seed=args.seed,
        ),
        source_parquet=args.source_parquet,
        parquet_text_column=args.parquet_text_column,
        parquet_dir=args.parquet_dir,
        keep_work_artifacts=args.keep_work_artifacts,
        export_parquet=args.export_parquet,
        parquet_compression=args.parquet_compression,
        publish_ollama=args.publish_ollama,
        ollama_timeout=args.ollama_timeout,
    )

    print("\n=== RESUMO FINAL ===")
    origin_info = result["source_parquet"] or result["source_dir"]
    print(f"Origem: {origin_info}")
    print(f"Modelo de treinamento: {result['training_model_dir']}")
    print(f"Rodadas executadas: {', '.join(result['rounds_processed'])}")

    for snapshot in result["snapshots"]:
        print(f"Snapshot {snapshot['round']}: {snapshot['modelfile']}")
        if snapshot.get("ollama_model"):
            print(f"  Ollama: {snapshot['ollama_model']}")

    for release in result["releases"]:
        print(f"{release['release_name']}: {release['modelfile']}")
        if release.get("ollama_model"):
            print(f"  Ollama: {release['ollama_model']}")
    print(f"FINAL: {result['final']['modelfile']}")
    if result["final"].get("ollama_model"):
        print(f"  Ollama: {result['final']['ollama_model']}")
