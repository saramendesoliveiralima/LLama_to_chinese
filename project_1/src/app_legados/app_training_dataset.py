"""Interface de linha de comando para geração de datasets de treinamento."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.app_ia.dataset_builder import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_GGUF_PATH,
    DEFAULT_OUTPUT_FINETUNING,
    DEFAULT_OUTPUT_JSONL,
    DEFAULT_OUTPUT_SUMMARY,
    DEFAULT_TRAINING_DIR,
    DEFAULT_TRAINING_MODEL_DIR,
    build_training_dataset,
    build_training_dataset_from_parquet,
    convert_jsonl_to_finetuning_dataset,
    prepare_training_workspace,
    save_model_artifacts,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera um dataset JSONL com análise SWPC para arquivos em assets/training e converte para fine-tuning de LLM."
    )
    parser.add_argument(
        "--source-parquet",
        type=Path,
        default=None,
        help="Caminho para arquivo .parquet ou pasta contendo arquivos Parquet.",
    )
    parser.add_argument(
        "--parquet-text-column",
        type=str,
        default="text",
        help="Nome da coluna de texto no arquivo Parquet (padrão: 'text').",
    )
    parser.add_argument(
        "--training-dir",
        type=Path,
        default=DEFAULT_TRAINING_DIR,
        help="Diretório contendo os arquivos .txt de treinamento.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help="Caminho para o banco SQLite SWPC (.sqlite).",
    )
    parser.add_argument(
        "--output-jsonl",
        type=Path,
        default=DEFAULT_OUTPUT_JSONL,
        help="Arquivo JSONL de saída do dataset.",
    )
    parser.add_argument(
        "--output-summary",
        type=Path,
        default=DEFAULT_OUTPUT_SUMMARY,
        help="Arquivo JSON de resumo do dataset.",
    )
    parser.add_argument(
        "--output-finetuning",
        type=Path,
        default=DEFAULT_OUTPUT_FINETUNING,
        help="Arquivo JSONL de saída no formato de fine-tuning para LLM.",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Número máximo de arquivos .txt a processar. Útil para testes rápidos.",
    )
    parser.add_argument(
        "--training-model-dir",
        type=Path,
        default=DEFAULT_TRAINING_MODEL_DIR,
        help="Pasta raiz do treinamento. Ela será criada/limpa antes do início do treino.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Diretório para salvar o checkpoint do modelo treinado.",
    )
    parser.add_argument(
        "--gguf-path",
        type=Path,
        default=DEFAULT_GGUF_PATH,
        help="Caminho do arquivo GGUF exportado para uso com Ollama.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="swpc-llama",
        help="Nome do modelo para registrar no manifest de exportação Ollama.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    prepare_training_workspace(args.training_model_dir)

    if args.output_jsonl == DEFAULT_OUTPUT_JSONL or not args.output_jsonl.is_absolute():
        args.output_jsonl = args.training_model_dir / args.output_jsonl.name
    if args.output_summary == DEFAULT_OUTPUT_SUMMARY or not args.output_summary.is_absolute():
        args.output_summary = args.training_model_dir / args.output_summary.name
    if args.output_finetuning == DEFAULT_OUTPUT_FINETUNING or not args.output_finetuning.is_absolute():
        args.output_finetuning = args.training_model_dir / args.output_finetuning.name
    if args.checkpoint_dir == DEFAULT_CHECKPOINT_DIR or not args.checkpoint_dir.is_absolute():
        args.checkpoint_dir = args.training_model_dir / args.checkpoint_dir.name
    if args.gguf_path == DEFAULT_GGUF_PATH or not args.gguf_path.is_absolute():
        args.gguf_path = args.training_model_dir / args.gguf_path.name

    if args.source_parquet is not None:
        result = build_training_dataset_from_parquet(
            parquet_source=args.source_parquet,
            db_path=args.db_path,
            output_jsonl=args.output_jsonl,
            output_summary=args.output_summary,
            max_records=args.max_files,
            text_column=args.parquet_text_column,
        )
    else:
        result = build_training_dataset(
            training_dir=args.training_dir,
            db_path=args.db_path,
            output_jsonl=args.output_jsonl,
            output_summary=args.output_summary,
            max_files=args.max_files,
        )

    finetuning_result = convert_jsonl_to_finetuning_dataset(
        input_jsonl=args.output_jsonl,
        output_finetuning_path=args.output_finetuning,
    )
    export_result = save_model_artifacts(
        model=None,
        tokenizer=None,
        checkpoint_dir=args.checkpoint_dir,
        gguf_path=args.gguf_path,
        model_name=args.model_name,
    )

    print("Dataset SWPC gerado com sucesso.")
    print(f"Arquivos processados: {result['aggregate_summary']['files_processed']}")
    print(f"Registros no dataset: {result['dataset_records']}")
    print(f"Arquivo JSONL: {result['output_jsonl']}")
    print(f"Arquivo de resumo: {result['output_summary']}")
    print(f"Arquivo de fine-tuning: {finetuning_result['output_finetuning']}")
    print(f"Checkpoints salvos em: {export_result['checkpoint_dir']}")
    print(f"Arquivo GGUF: {export_result['gguf_path']}")
    print(f"Registros de fine-tuning: {finetuning_result['records_generated']}")


if __name__ == "__main__":
    main()
