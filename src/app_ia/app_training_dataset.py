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
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_TRAINING_DIR = BASE_DIR / "assets" / "training"
DEFAULT_DB_PATH = BASE_DIR / "assets" / "data" / "swpc_bnf_db.sqlite"
DEFAULT_OUTPUT_JSONL = BASE_DIR / "outputs" / "training_dataset_swpc.jsonl"
DEFAULT_OUTPUT_SUMMARY = BASE_DIR / "outputs" / "training_dataset_swpc_summary.json"
DEFAULT_OUTPUT_FINETUNING = BASE_DIR / "outputs" / "llm_finetuning_dataset.jsonl"
CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def to_relative_path(path: Path) -> str:
    """Retorna o caminho relativo a BASE_DIR se for subcaminho, senão o caminho original em str."""
    try:
        return str(path.resolve().relative_to(BASE_DIR.resolve()))
    except ValueError:
        return str(path)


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
) -> dict[str, Any]:
    """Gera o dataset JSONL e o resumo com base nos arquivos de treinamento."""
    if not training_dir.exists():
        raise FileNotFoundError(f"Diretório de treinamento não encontrado: {training_dir}")

    swpc_map = load_swpc_character_map(db_path)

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

    for file_path in training_files:
        text = read_text_file(file_path)
        if not text:
            continue

        token_analysis, file_summary = analyze_text_tokens(text, swpc_map)

        record = {
            "id": file_path.stem,
            "source_file": file_path.name,
            "source_path": to_relative_path(file_path),
            "text": text,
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


def convert_jsonl_to_finetuning_dataset(
    input_jsonl: Path,
    output_finetuning_path: Path,
    max_records: int | None = None,
) -> dict[str, Any]:
    """Converte o JSONL gerado em um dataset de fine-tuning em formato chat.

    Cada exemplo do dataset final é transformado em um registro do tipo:
    {
        "messages": [
            {"role": "system", "content": ...},
            {"role": "user", "content": ...},
            {"role": "assistant", "content": ...}
        ]
    }
    """
    if not input_jsonl.exists():
        raise FileNotFoundError(f"Arquivo JSONL de entrada não encontrado: {input_jsonl}")

    records: list[dict[str, Any]] = []
    with input_jsonl.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(json.loads(line))

    if max_records is not None:
        records = records[:max_records]

    finetuning_records: list[dict[str, Any]] = []
    for record in records:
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
                "swpc_analysis": token_summary,
            },
            ensure_ascii=False,
            indent=2,
        )

        finetuning_records.append(
            {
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
        )

    output_finetuning_path.parent.mkdir(parents=True, exist_ok=True)
    with output_finetuning_path.open("w", encoding="utf-8") as handle:
        for entry in finetuning_records:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    return {
        "input_jsonl": str(input_jsonl),
        "output_finetuning": str(output_finetuning_path),
        "records_generated": len(finetuning_records),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Gera um dataset JSONL com análise SWPC para arquivos em assets/training e converte para fine-tuning de LLM."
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
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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

    print("Dataset SWPC gerado com sucesso.")
    print(f"Arquivos processados: {result['aggregate_summary']['files_processed']}")
    print(f"Registros no dataset: {result['dataset_records']}")
    print(f"Arquivo JSONL: {result['output_jsonl']}")
    print(f"Arquivo de resumo: {result['output_summary']}")
    print(f"Arquivo de fine-tuning: {finetuning_result['output_finetuning']}")
    print(f"Registros de fine-tuning: {finetuning_result['records_generated']}")


if __name__ == "__main__":
    main()
