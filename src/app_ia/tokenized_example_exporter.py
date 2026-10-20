"""Gera exemplos JSON detalhados processados pelo tokenizador atual."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from src.asset_directories import ASSETS_DIR_NAME, DATA_DIR_NAME
from src.app_ia.tokenizer import ChineseTokenizer
from src.output_directories import OUTPUTS_DIR_NAME, TOKENIZED_DIR_NAME

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB = BASE_DIR / ASSETS_DIR_NAME / DATA_DIR_NAME / "swpc_bnf_db.sqlite"
DEFAULT_OUTPUT = BASE_DIR / OUTPUTS_DIR_NAME / TOKENIZED_DIR_NAME


def load_example_words(db_path: Path, count: int) -> list[str]:
    """Seleciona palavras chinesas cadastradas, priorizando estruturas compostas."""
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        rows = connection.execute(
            """
            SELECT w.word_text
            FROM swwc_words w
            WHERE w.word_text IS NOT NULL AND w.word_text <> ''
            ORDER BY LENGTH(w.word_text) DESC, w.word_id
            LIMIT ?
            """,
            (max(count, 10),),
        ).fetchall()
    words = list(dict.fromkeys(row[0] for row in rows))
    if len(words) < count:
        raise ValueError(f"O banco possui apenas {len(words)} palavras para exportar; sao necessarias {count}.")
    return words[:count]


def safe_filename(value: str) -> str:
    return re.sub(r"[^\w\-\u4e00-\u9fff]+", "_", value).strip("_") or "token"


def export_examples(db_path: Path, output_dir: Path, count: int = 10) -> dict[str, Any]:
    tokenizer = ChineseTokenizer(db_path)
    words = load_example_words(db_path, count)
    output_dir.mkdir(parents=True, exist_ok=True)
    index: list[dict[str, Any]] = []

    for position, word in enumerate(words, start=1):
        decoded = tokenizer.decode(word)
        payload = {
            "example_number": position,
            "source": "swwc_words",
            "input": word,
            "decoded": decoded,
        }
        output_path = output_dir / f"{position:02d}_{safe_filename(word)}.json"
        output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        index.append({
            "example_number": position,
            "word": word,
            "file": output_path.name,
            "character_count": decoded["character_count"],
            "word_count": decoded["word_count"],
        })

    index_path = output_dir / "index.json"
    index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"count": len(index), "output_dir": str(output_dir), "index": str(index_path), "examples": index}


def main() -> None:
    parser = argparse.ArgumentParser(description="Exporta exemplos JSON do tokenizador SWC/SWPC.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    result = export_examples(args.db, args.output, args.count)
    print(f"Exemplos exportados: {result['count']}")
    print(f"Pasta: {result['output_dir']}")
    print(f"Indice: {result['index']}")
    for example in result["examples"]:
        print(f"- {example['word']}: {example['file']}")


if __name__ == "__main__":
    main()
