"""Tokenizacao e decodificacao de palavras chinesas com SWC/SWPC."""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from typing import Any

from src.asset_directories import ASSETS_DIR_NAME, DATA_DIR_NAME
from src.output_directories import OUTPUTS_DIR_NAME, TOKENIZED_DIR_NAME

CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")
CHINESE_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


class ChineseTokenizer:
    """Segmenta texto chines e decodifica cada palavra usando o banco SWC/SWPC."""

    def __init__(self, db_path: Path | str, character_map: dict[str, list[str]] | None = None) -> None:
        self.db_path = Path(db_path)
        self.character_map = character_map if character_map is not None else self._load_character_map()
        self.word_map = self._load_word_map()
        self.structure_map = self._load_structure_map()
        self.code_map = self._load_code_map()

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"Banco SWPC nao encontrado: {self.db_path}")
        connection = sqlite3.connect(f"file:{self.db_path}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def _load_character_map(self) -> dict[str, list[str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT h.character_char, hs.position, s.component_char
                FROM hanzi h
                LEFT JOIN hanzi_swpc hs ON hs.hanzi_id = h.hanzi_id
                LEFT JOIN swpc_code s ON s.code_id = hs.code_id
                ORDER BY h.hanzi_id, hs.position
                """
            ).fetchall()
        result: dict[str, list[str]] = {}
        for row in rows:
            character = row["character_char"].strip() if row["character_char"] else ""
            component = row["component_char"].strip() if row["component_char"] else ""
            if character:
                components = result.setdefault(character, [])
                if component and component not in components:
                    components.append(component)
        return result

    def _load_word_map(self) -> dict[str, dict[str, Any]]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT w.word_text, w.swwc_expression, wc.position, wc.char_text, wc.hanzi_id
                    FROM swwc_words w
                    LEFT JOIN swwc_word_components wc ON wc.word_id = w.word_id
                    ORDER BY w.word_id, wc.position
                    """
                ).fetchall()
        except sqlite3.OperationalError:
            return {}
        result: dict[str, dict[str, Any]] = {}
        for row in rows:
            word = row["word_text"]
            if not word:
                continue
            entry = result.setdefault(word, {"expression": row["swwc_expression"], "chars": [], "hanzi_ids": []})
            if row["char_text"] and row["char_text"] not in entry["chars"]:
                entry["chars"].append(row["char_text"])
            if row["hanzi_id"] is not None and row["hanzi_id"] not in entry["hanzi_ids"]:
                entry["hanzi_ids"].append(row["hanzi_id"])
        return result

    def _load_structure_map(self) -> dict[str, Any]:
        try:
            with self._connect() as connection:
                rows = connection.execute(
                    """
                    SELECT h.character_char, b.bnf_structure
                    FROM bnf_structures b
                    JOIN hanzi h ON h.hanzi_id = b.hanzi_id
                    """
                ).fetchall()
        except sqlite3.OperationalError:
            return {}
        result: dict[str, Any] = {}
        for row in rows:
            try:
                result[row["character_char"]] = json.loads(row["bnf_structure"])
            except (TypeError, json.JSONDecodeError):
                continue
        return result

    def _load_code_map(self) -> dict[str, str]:
        try:
            with self._connect() as connection:
                rows = connection.execute("SELECT code_unit, component_char FROM swpc_code").fetchall()
        except sqlite3.OperationalError:
            return {}
        return {
            row["code_unit"].strip(): row["component_char"].strip()
            for row in rows
            if row["code_unit"] and row["component_char"]
        }

    def _resolve_structure(self, structure: Any) -> Any:
        if isinstance(structure, dict):
            return {
                key: (self._code_map_value(value) if key == "v" else self._resolve_structure(value))
                for key, value in structure.items()
            }
        return structure

    def _code_map_value(self, value: Any) -> Any:
        return {"code": value, "char": self.code_map.get(value, value)}

    def _structure_tree(self, structure: Any) -> Any:
        """Converte BNF em uma arvore uniforme para consumo por modelos."""
        if not isinstance(structure, dict):
            return None
        if "v" in structure:
            code = structure["v"]
            return {
                "type": "component",
                "code": code,
                "char": self.code_map.get(code, code),
            }
        operator = structure.get("op")
        children = []
        for key in ("l", "r", "b", "m", "t"):
            if key in structure:
                child = self._structure_tree(structure[key])
                if child is not None:
                    children.append({"position": key, "node": child})
        return {
            "type": "operation",
            "operator": operator,
            "delimiter": structure.get("delim"),
            "children": children,
        }

    def tokenize(self, text: str) -> list[str]:
        """Retorna palavras chinesas, priorizando entradas SWC mais longas."""
        tokens: list[str] = []
        for run in CHINESE_RUN_RE.findall(text):
            position = 0
            while position < len(run):
                candidates = [word for word in self.word_map if run.startswith(word, position)]
                token = max(candidates, key=len) if candidates else run[position]
                tokens.append(token)
                position += len(token)
        return tokens

    def decode_character(
        self,
        character: str,
        depth: int = 0,
        ancestors: tuple[str, ...] = (),
        max_depth: int = 16,
    ) -> dict[str, Any]:
        """Decodifica um caractere e seus componentes SWPC recursivamente."""
        components = self.character_map.get(character, [])
        is_cycle = character in ancestors
        children: list[dict[str, Any]] = []
        if not is_cycle and depth < max_depth:
            children = [
                self.decode_character(component, depth + 1, ancestors + (character,), max_depth)
                for component in components
                if component != character
            ]
        return {
            "char": character,
            "depth": depth,
            "swpc_components": components,
            "swpc_structure": self._resolve_structure(self.structure_map.get(character)),
            "structure_tree": self._structure_tree(self.structure_map.get(character)),
            "component_count": len(components),
            "decoded": bool(components),
            "children": children,
            "cycle_detected": is_cycle,
            "max_depth_reached": depth >= max_depth,
        }

    def decode_word(self, word: str) -> dict[str, Any]:
        """Converte uma palavra em uma arvore JSON recursiva de SWPC."""
        characters = []
        for char in word:
            if not CHINESE_RE.fullmatch(char):
                continue
            characters.append(self.decode_character(char))
        word_info = self.word_map.get(word, {})
        expression = word_info.get("expression")
        try:
            word_structure = json.loads(expression) if expression else None
        except (TypeError, json.JSONDecodeError):
            word_structure = expression
        return {
            "word": word,
            "decoded": bool(characters),
            "swc_expression": expression,
            "word_structure": word_structure,
            "characters": characters,
            "swpc_components": list(dict.fromkeys(component for item in characters for component in item["swpc_components"])),
            "has_word_mapping": bool(word_info),
        }

    def decode(self, text: str) -> dict[str, Any]:
        """Retorna decodificacao completa nos niveis de caractere e palavra."""
        words = self.tokenize(text)
        decoded_words = [self.decode_word(word) for word in words]
        decoded_characters = [
            {
                "position": position,
                **self.decode_character(char),
            }
            for position, char in enumerate(text)
            if CHINESE_RE.fullmatch(char)
        ]
        return {
            "text": text,
            "words": decoded_words,
            "word_level": decoded_words,
            "character_level": decoded_characters,
            "word_count": len(decoded_words),
            "character_count": len(decoded_characters),
            "decoded_word_count": sum(1 for word in decoded_words if word["decoded"]),
        }


def main() -> None:
    """Executa a decodificacao de frases pela linha de comando."""
    parser = argparse.ArgumentParser(description="Tokeniza e decodifica frases chinesas com SWC/SWPC.")
    parser.add_argument("phrases", nargs="*", help="Uma ou mais frases chinesas entre aspas.")
    parser.add_argument(
        "--db",
        type=Path,
        default=Path(__file__).resolve().parents[2] / ASSETS_DIR_NAME / DATA_DIR_NAME / "swpc_bnf_db.sqlite",
    )
    parser.add_argument("--level", choices=("character", "word", "both"), default="both")
    parser.add_argument(
        "--token_example",
        action="store_true",
        help=f"Processa e salva pelo menos 10 palavras do banco em {OUTPUTS_DIR_NAME}/{TOKENIZED_DIR_NAME}.",
    )
    parser.add_argument(
        "--tokenized-output",
        type=Path,
        default=Path(__file__).resolve().parents[2] / OUTPUTS_DIR_NAME / TOKENIZED_DIR_NAME,
        help="Pasta onde os exemplos tokenizados serao salvos.",
    )
    parser.add_argument("--pretty", action="store_true", help="Formata cada JSON com indentacao.")
    args = parser.parse_args()

    if args.token_example:
        from src.app_ia.tokenized_example_exporter import export_examples

        result = export_examples(args.db, args.tokenized_output, count=10)
        print(f"Exemplos tokenizados salvos: {result['count']}")
        print(f"Pasta: {result['output_dir']}")
        print(f"Indice: {result['index']}")
        return

    if not args.phrases:
        parser.error("informe uma frase ou use --token_example")

    tokenizer = ChineseTokenizer(args.db)
    for phrase in args.phrases:
        decoded = tokenizer.decode(phrase)
        if args.level in ("character", "both"):
            for character in decoded["character_level"]:
                print(json.dumps(character, ensure_ascii=False, indent=2 if args.pretty else None))
        if args.level in ("word", "both"):
            for word in decoded["word_level"]:
                print(json.dumps(word, ensure_ascii=False, indent=2 if args.pretty else None))


if __name__ == "__main__":
    main()
