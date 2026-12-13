from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.app_ia.tokenized_example_exporter import (
    export_examples,
    load_example_words,
    main,
    safe_filename,
)


class TokenizedExampleExporterTest(unittest.TestCase):
    def _database(self, path: Path, words: list[str]) -> None:
        with sqlite3.connect(path) as connection:
            connection.execute(
                "CREATE TABLE swwc_words (word_id INTEGER PRIMARY KEY, word_text TEXT)"
            )
            connection.executemany(
                "INSERT INTO swwc_words (word_text) VALUES (?)",
                [(word,) for word in words],
            )

    def test_load_example_words_returns_unique_longest_words_first(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "words.sqlite"
            self._database(db_path, ["中", "中国", "中", "中国人"])

            self.assertEqual(load_example_words(db_path, 3), ["中国人", "中国", "中"])

    def test_load_example_words_requires_requested_count(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "words.sqlite"
            self._database(db_path, ["中", "国"])

            with self.assertRaisesRegex(ValueError, "apenas 2 palavras"):
                load_example_words(db_path, 3)

    def test_safe_filename_replaces_unsafe_characters_and_has_fallback(self) -> None:
        self.assertEqual(safe_filename("你好 / world"), "你好_world")
        self.assertEqual(safe_filename("///"), "token")

    def test_export_examples_writes_each_example_and_index(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            db_path = base_dir / "words.sqlite"
            output_dir = base_dir / "output"
            self._database(db_path, ["中", "中国"])

            def fake_decode(word: str) -> dict[str, int]:
                return {"character_count": len(word), "word_count": 1}

            with patch(
                "src.app_ia.tokenized_example_exporter.ChineseTokenizer"
            ) as tokenizer_class:
                tokenizer_class.return_value.decode.side_effect = fake_decode
                result = export_examples(db_path, output_dir, count=2)

            self.assertEqual(result["count"], 2)
            self.assertEqual(result["output_dir"], str(output_dir))
            index_path = Path(result["index"])
            index = json.loads(index_path.read_text(encoding="utf-8"))
            self.assertEqual([item["word"] for item in index], ["中国", "中"])
            for item in index:
                payload = json.loads(
                    (output_dir / item["file"]).read_text(encoding="utf-8")
                )
                self.assertEqual(payload["source"], "swwc_words")
                self.assertEqual(payload["input"], item["word"])
                self.assertEqual(payload["decoded"]["character_count"], len(item["word"]))

    def test_main_exports_using_command_line_options(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "words.sqlite"
            output_dir = Path(temp_dir) / "export"
            result = {
                "count": 1,
                "output_dir": str(output_dir),
                "index": str(output_dir / "index.json"),
                "examples": [{"word": "中国", "file": "01_中国.json"}],
            }
            with (
                patch(
                    "sys.argv",
                    ["tokenized_example_exporter", "--db", str(db_path), "--output", str(output_dir), "--count", "1"],
                ),
                patch(
                    "src.app_ia.tokenized_example_exporter.export_examples",
                    return_value=result,
                ) as export,
            ):
                main()

            export.assert_called_once_with(db_path, output_dir, 1)


if __name__ == "__main__":
    unittest.main()
