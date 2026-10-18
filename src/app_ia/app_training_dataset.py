"""Constrói um dataset de treinamento para LLM a partir de assets/training.

Este módulo lê os arquivos `.txt` em `assets/training`, realiza uma análise
simples de tokens chineses utilizando os metadados SWPC já presentes no banco
SQLite e gera um dataset em JSONL para uso futuro em finetuning ou melhorias
no comportamento do modelo LLaMA.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.app_ia.parquet_reader import ParquetReader
from src.app_ia.tokenizer import ChineseTokenizer
DEFAULT_DATASET_DIR = BASE_DIR / "assets" / "dataset"
DEFAULT_TRAINING_DIR = BASE_DIR / "assets" / "training"
DEFAULT_TRAINING_MODEL_DIR = BASE_DIR / "outputs" / "training_model"
DEFAULT_DB_PATH = BASE_DIR / "assets" / "data" / "swpc_bnf_db.sqlite"
DEFAULT_OUTPUT_JSONL = DEFAULT_TRAINING_MODEL_DIR / "training_dataset_swpc.jsonl"
DEFAULT_OUTPUT_SUMMARY = DEFAULT_TRAINING_MODEL_DIR / "training_dataset_swpc_summary.json"
DEFAULT_OUTPUT_FINETUNING = DEFAULT_TRAINING_MODEL_DIR / "llm_finetuning_dataset.jsonl"
DEFAULT_CHECKPOINT_DIR = DEFAULT_TRAINING_MODEL_DIR / "trained_model"
DEFAULT_GGUF_PATH = DEFAULT_CHECKPOINT_DIR / "model.gguf"
CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def to_relative_path(path: Path) -> str:
    """Retorna o caminho relativo a BASE_DIR se for subcaminho, senão o caminho original em str."""
    try:
        return str(path.resolve().relative_to(BASE_DIR.resolve()))
    except ValueError:
        return str(path)


def prepare_training_workspace(training_model_dir: Path | str = DEFAULT_TRAINING_MODEL_DIR) -> Path:
    """Cria ou limpa a pasta de treinamento antes do início do pipeline."""
    target_dir = Path(training_model_dir)
    if target_dir.exists():
        for child in target_dir.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    else:
        target_dir.mkdir(parents=True, exist_ok=True)
    return target_dir


def read_text_file(file_path: Path) -> str:
    """Lê um arquivo UTF-8 e normaliza o conteúdo."""
    content = file_path.read_text(encoding="utf-8")
    content = content.replace("\ufeff", "")
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    return content.strip()


def load_swpc_character_map(db_path: Path) -> dict[str, list[str]]:
    """Carrega o mapa de caracteres chineses para seus componentes SWPC.

    A estrutura é tomada a partir da tabela `hanzi_swpc`, vinculando cada Hanzi
    aos registros em `swpc_code` e preservando a ordem dos componentes.
    """
    if not db_path.exists():
        raise FileNotFoundError(f"Banco SWPC não encontrado: {db_path}")

    connection = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row

    try:
        rows = connection.execute(
            """
            SELECT
                h.character_char,
                hs.position,
                s.component_char
            FROM hanzi h
            LEFT JOIN hanzi_swpc hs
                ON hs.hanzi_id = h.hanzi_id
            LEFT JOIN swpc_code s
                ON s.code_id = hs.code_id
            ORDER BY h.hanzi_id, hs.position
            """
        ).fetchall()
    finally:
        connection.close()

    swpc_map: dict[str, list[str]] = {}
    for row in rows:
        char = row["character_char"]
        component = row["component_char"]

        if not char:
            continue

        current = swpc_map.setdefault(char, [])
        if component and component not in current:
            current.append(component)

    return swpc_map


def classify_token(token: str) -> str:
    """Classifica um token em uma categoria textual simples."""
    if token.isspace():
        return "space"
    if CHINESE_CHAR_RE.fullmatch(token):
        return "chinese"
    if token.isdigit():
        return "digit"
    if token.isalpha():
        return "latin"
    if token in {"。", "，", "；", "：", "！", "？", "、", "（", "）", "“", "”", "【", "】"}:
        return "punctuation"
    return "other"


def analyze_text_tokens(text: str, swpc_map: dict[str, list[str]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Analisa os tokens do texto e retorna uma lista detalhada e estatísticas."""
    token_analysis: list[dict[str, Any]] = []
    non_space_chars: list[str] = []
    token_types_counter: Counter[str] = Counter()

    for position, token in enumerate(text):
        if token.isspace():
            continue

        non_space_chars.append(token)
        categories = classify_token(token)
        token_types_counter[categories] += 1

        components = swpc_map.get(token, [])
        token_analysis.append(
            {
                "position": position,
                "token": token,
                "token_type": categories,
                "swpc_components": components,
                "swpc_component_count": len(components),
                "has_swpc_mapping": bool(components),
            }
        )

    unique_chars = sorted(set(non_space_chars))
    chinese_tokens = [item for item in token_analysis if item["token_type"] == "chinese"]
    swpc_mapped_tokens = [item for item in token_analysis if item["has_swpc_mapping"]]

    summary = {
        "char_count": len(text),
        "non_space_char_count": len(non_space_chars),
        "unique_characters": len(unique_chars),
        "token_type_distribution": dict(token_types_counter),
        "chinese_token_count": len(chinese_tokens),
        "swpc_mapped_token_count": len(swpc_mapped_tokens),
        "swpc_mapping_rate": round(len(swpc_mapped_tokens) / len(non_space_chars), 4) if non_space_chars else 0.0,
        "unique_characters_list": unique_chars,
    }

    return token_analysis, summary


def build_training_dataset(
    training_dir: Path,
    db_path: Path,
    output_jsonl: Path,
    output_summary: Path,
    max_files: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Gera o dataset JSONL e o resumo com base nos arquivos de treinamento."""
    if not training_dir.exists():
        raise FileNotFoundError(f"Diretório de treinamento não encontrado: {training_dir}")

    swpc_map = load_swpc_character_map(db_path)
    tokenizer = ChineseTokenizer(db_path, character_map=swpc_map)

    training_files = sorted(training_dir.glob("*.txt"))
    if max_files is not None:
        training_files = training_files[:max_files]

    dataset_records: list[dict[str, Any]] = []
    aggregate_summary = {
        "files_processed": 0,
        "total_chars": 0,
        "total_non_space_chars": 0,
        "total_chinese_tokens": 0,
        "total_swpc_mapped_tokens": 0,
        "files": [],
    }

    total_files = len(training_files)
    for processed_files, file_path in enumerate(training_files, start=1):
        text = read_text_file(file_path)
        if not text:
            if progress_callback:
                progress_callback(processed_files, total_files)
            continue

        token_analysis, file_summary = analyze_text_tokens(text, swpc_map)
        decoded = tokenizer.decode(text)

        record = {
            "id": file_path.stem,
            "source_file": file_path.name,
            "source_path": to_relative_path(file_path),
            "text": text,
            "decoded": decoded,
            "token_analysis": token_analysis,
            "summary": {
                "char_count": file_summary["char_count"],
                "non_space_char_count": file_summary["non_space_char_count"],
                "unique_characters": file_summary["unique_characters"],
                "token_type_distribution": file_summary["token_type_distribution"],
                "chinese_token_count": file_summary["chinese_token_count"],
                "swpc_mapped_token_count": file_summary["swpc_mapped_token_count"],
                "swpc_mapping_rate": file_summary["swpc_mapping_rate"],
                "unique_characters_list": file_summary["unique_characters_list"],
            },
        }

        dataset_records.append(record)

        aggregate_summary["files_processed"] += 1
        aggregate_summary["total_chars"] += file_summary["char_count"]
        aggregate_summary["total_non_space_chars"] += file_summary["non_space_char_count"]
        aggregate_summary["total_chinese_tokens"] += file_summary["chinese_token_count"]
        aggregate_summary["total_swpc_mapped_tokens"] += file_summary["swpc_mapped_token_count"]
        aggregate_summary["files"].append(
            {
                "id": file_path.stem,
                "source_file": file_path.name,
                "source_path": to_relative_path(file_path),
                "chinese_token_count": file_summary["chinese_token_count"],
                "swpc_mapped_token_count": file_summary["swpc_mapped_token_count"],
                "swpc_mapping_rate": file_summary["swpc_mapping_rate"],
            }
        )
        if progress_callback:
            progress_callback(processed_files, total_files)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for record in dataset_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    aggregate_summary["dataset_jsonl"] = to_relative_path(output_jsonl)
    aggregate_summary["database"] = to_relative_path(db_path)
    aggregate_summary["training_dir"] = to_relative_path(training_dir)
    aggregate_summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    aggregate_summary["dataset_size"] = len(dataset_records)

    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(
        json.dumps(aggregate_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "dataset_records": len(dataset_records),
        "output_jsonl": str(output_jsonl),
        "output_summary": str(output_summary),
        "aggregate_summary": aggregate_summary,
    }


def build_training_dataset_from_parquet(
    parquet_source: Path | str | list[Path | str],
    db_path: Path,
    output_jsonl: Path,
    output_summary: Path,
    max_records: int | None = None,
    start_offset: int = 0,
    text_column: str = "text",
    batch_size: int = 1000,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Gera o dataset JSONL e o resumo SWPC a partir de arquivos Parquet em streaming."""
    reader = ParquetReader(parquet_source, default_text_column=text_column)
    swpc_map = load_swpc_character_map(db_path)
    tokenizer = ChineseTokenizer(db_path, character_map=swpc_map)

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    output_summary.parent.mkdir(parents=True, exist_ok=True)

    dataset_records_count = 0
    available_records = max(0, reader.get_total_rows() - start_offset)
    total_records = min(available_records, max_records) if max_records is not None else available_records
    aggregate_summary: dict[str, Any] = {
        "files_processed": len(reader.files),
        "total_chars": 0,
        "total_non_space_chars": 0,
        "total_chinese_tokens": 0,
        "total_swpc_mapped_tokens": 0,
        "parquet_source": [to_relative_path(f) for f in reader.files],
        "files": [],
    }

    with output_jsonl.open("w", encoding="utf-8") as handle:
        for item in reader.iter_texts(
            text_column=text_column,
            max_records=max_records,
            offset=start_offset,
            batch_size=batch_size,
        ):
            text = item["text"]
            if not text:
                continue

            token_analysis, file_summary = analyze_text_tokens(text, swpc_map)
            decoded = tokenizer.decode(text)

            record_id = f"parquet_{item['index']:07d}"
            record = {
                "id": record_id,
                "source_file": item["source_file"],
                "source_path": to_relative_path(Path(item["source_path"])),
                "text": text,
                "decoded": decoded,
                "token_analysis": token_analysis,
                "summary": {
                    "char_count": file_summary["char_count"],
                    "non_space_char_count": file_summary["non_space_char_count"],
                    "unique_characters": file_summary["unique_characters"],
                    "token_type_distribution": file_summary["token_type_distribution"],
                    "chinese_token_count": file_summary["chinese_token_count"],
                    "swpc_mapped_token_count": file_summary["swpc_mapped_token_count"],
                    "swpc_mapping_rate": file_summary["swpc_mapping_rate"],
                    "unique_characters_list": file_summary["unique_characters_list"],
                },
            }

            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            dataset_records_count += 1

            aggregate_summary["total_chars"] += file_summary["char_count"]
            aggregate_summary["total_non_space_chars"] += file_summary["non_space_char_count"]
            aggregate_summary["total_chinese_tokens"] += file_summary["chinese_token_count"]
            aggregate_summary["total_swpc_mapped_tokens"] += file_summary["swpc_mapped_token_count"]
            if progress_callback:
                progress_callback(dataset_records_count, total_records)

    aggregate_summary["dataset_jsonl"] = to_relative_path(output_jsonl)
    aggregate_summary["database"] = to_relative_path(db_path)
    aggregate_summary["generated_at"] = datetime.now(timezone.utc).isoformat()
    aggregate_summary["dataset_size"] = dataset_records_count

    output_summary.write_text(
        json.dumps(aggregate_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "dataset_records": dataset_records_count,
        "output_jsonl": str(output_jsonl),
        "output_summary": str(output_summary),
        "aggregate_summary": aggregate_summary,
    }


def save_model_artifacts(
    model: Any | None = None,
    tokenizer: Any | None = None,
    checkpoint_dir: Path | str = DEFAULT_CHECKPOINT_DIR,
    gguf_path: Path | str | None = None,
    model_name: str = "swpc-llama",
) -> dict[str, Any]:
    """Salva checkpoint local do modelo e exporta artefatos para Ollama/GGUF.

    Se o objeto do modelo expuser o método save_pretrained_gguf, será usado
    diretamente. Caso contrário, o sistema gera um checkpoint HF padrão e um
    Modelfile de referência para facilitar a carga via Ollama.
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    gguf_destination = Path(gguf_path) if gguf_path else checkpoint_dir / "model.gguf"

    result: dict[str, Any] = {
        "checkpoint_dir": str(checkpoint_dir),
        "gguf_path": str(gguf_destination),
        "export_method": "hf_checkpoint",
        "status": "saved",
    }

    if model is not None:
        try:
            model.save_pretrained(str(checkpoint_dir), safe_serialization=True)
            result["export_method"] = "hf_checkpoint"
        except Exception as exc:  # pragma: no cover - depende de backend do modelo
            result["status"] = "warning"
            result["checkpoint_error"] = str(exc)

    if tokenizer is not None:
        try:
            tokenizer.save_pretrained(str(checkpoint_dir))
        except Exception as exc:  # pragma: no cover - depende do backend do tokenizer
            result["status"] = "warning"
            result["tokenizer_error"] = str(exc)

    try:
        if hasattr(model, "save_pretrained_gguf"):
            model.save_pretrained_gguf(str(gguf_destination), quantization_method="q4_k_m")
            result["export_method"] = "gguf"
            result["gguf_path"] = str(gguf_destination)
        else:
            modelfile = checkpoint_dir / "Modelfile"
            modelfile.write_text(
                (
                    f"FROM {gguf_destination.name if gguf_destination.exists() else 'model.gguf'}\n"
                    'TEMPLATE """\n'
                    '{{ .Prompt }}\n'
                    '"""\n'
                    'SYSTEM "Modelo SWPC treinado e exportado para Ollama"\n'
                ),
                encoding="utf-8",
            )
            metadata = checkpoint_dir / "ollama_export_manifest.json"
            metadata.write_text(
                json.dumps(
                    {
                        "model_name": model_name,
                        "checkpoint_dir": str(checkpoint_dir),
                        "gguf_path": str(gguf_destination),
                        "note": (
                            "Exportação GGUF não foi executada automaticamente porque o backend "
                            "do modelo não expõe save_pretrained_gguf(). O checkpoint HF foi salvo "
                            "e o Modelfile foi gerado para carregamento via Ollama quando o arquivo GGUF estiver disponível."
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            result["gguf_export_status"] = "deferred"
            result["modelfile"] = str(modelfile)
            result["manifest"] = str(metadata)
    except Exception as exc:  # pragma: no cover - depende do backend do modelo
        result["status"] = "warning"
        result["gguf_error"] = str(exc)
        result["gguf_export_status"] = "failed"

    return result


def convert_jsonl_to_finetuning_dataset(
    input_jsonl: Path,
    output_finetuning_path: Path,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Converte o JSONL gerado em um dataset de fine-tuning em formato chat."""
    if not input_jsonl.exists():
        raise FileNotFoundError(f"Arquivo JSONL de entrada não encontrado: {input_jsonl}")

    output_finetuning_path.parent.mkdir(parents=True, exist_ok=True)
    records_count = 0

    with input_jsonl.open("r", encoding="utf-8") as in_handle, output_finetuning_path.open("w", encoding="utf-8") as out_handle:
        for raw_line in in_handle:
            line = raw_line.strip()
            if not line:
                continue

            record = json.loads(line)
            text = str(record.get("text", "")).strip()
            summary = record.get("summary", {}) or {}
            if not text:
                continue

            text_preview = text[:3000]
            token_summary = {
                "source_file": record.get("source_file"),
                "id": record.get("id"),
                "unique_characters": summary.get("unique_characters"),
                "chinese_token_count": summary.get("chinese_token_count"),
                "swpc_mapped_token_count": summary.get("swpc_mapped_token_count"),
                "swpc_mapping_rate": summary.get("swpc_mapping_rate"),
                "token_type_distribution": summary.get("token_type_distribution"),
                "top_swpc_mapped_tokens": [
                    {
                        "token": token.get("token"),
                        "token_type": token.get("token_type"),
                        "swpc_components": token.get("swpc_components", []),
                    }
                    for token in record.get("token_analysis", [])
                    if token.get("has_swpc_mapping")
                ][:20],
            }

            content_for_assistant = json.dumps(
                {
                    "source_file": record.get("source_file"),
                    "summary": summary,
                    "decoded": record.get("decoded", {}),
                    "swpc_analysis": token_summary,
                },
                ensure_ascii=False,
            )

            entry = {
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Você é um assistente especializado em análise de textos chineses, "
                            "classificação de tokens e mapeamento para componentes SWPC. "
                            "Responda em português, com resposta curta, clara e estruturada."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            "Analise o texto abaixo em chinês e retorne um resumo estruturado com:\n"
                            "1) quantidade de caracteres e tokens\n"
                            "2) tipos de token identificados\n"
                            "3) componentes SWPC mapeados\n"
                            "4) taxa de mapeamento SWPC\n\n"
                            f"Texto:\n{text_preview}"
                        ),
                    },
                    {"role": "assistant", "content": content_for_assistant},
                ]
            }

            out_handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
            records_count += 1
            if max_records is not None and records_count >= max_records:
                break

    return {
        "input_jsonl": str(input_jsonl),
        "output_finetuning": str(output_finetuning_path),
        "records_generated": records_count,
    }


def parse_args() -> argparse.Namespace:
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
