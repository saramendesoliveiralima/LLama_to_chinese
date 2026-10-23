from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from src.app_ia.tokenizer import ChineseTokenizer, main
from src.app_ia.services import DatasetService, ModelTrainingService


class ChineseTokenizerTest(unittest.TestCase):
    def _empty_database(self, temp_dir: str) -> Path:
        db_path = Path(temp_dir) / "empty.sqlite"
        sqlite3.connect(db_path).close()
        return db_path

    def test_tokenize_and_decode_uses_swc_word_and_swpc_components(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "swpc.sqlite"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    CREATE TABLE swwc_words (word_id INTEGER PRIMARY KEY, word_text TEXT, swwc_expression TEXT);
                    CREATE TABLE swwc_word_components (word_id INTEGER, position INTEGER, char_text TEXT, hanzi_id INTEGER);
                    INSERT INTO hanzi VALUES (1, '中国');
                    INSERT INTO hanzi VALUES (2, '中');
                    INSERT INTO hanzi VALUES (3, '国');
                    INSERT INTO swpc_code VALUES (10, '口');
                    INSERT INTO swpc_code VALUES (11, '玉');
                    INSERT INTO hanzi_swpc VALUES (2, 10, 1);
                    INSERT INTO hanzi_swpc VALUES (3, 11, 1);
                    INSERT INTO swwc_words VALUES (1, '中国', 'LR(中,国)');
                    INSERT INTO swwc_word_components VALUES (1, 1, '中', 2);
                    INSERT INTO swwc_word_components VALUES (1, 2, '国', 3);
                    """
                )

            decoded = ChineseTokenizer(db_path).decode("中国中")

            self.assertEqual([item["word"] for item in decoded["words"]], ["中国", "中"])
            self.assertEqual(decoded["word_level"], decoded["words"])
            self.assertEqual([item["char"] for item in decoded["character_level"]], ["中", "国", "中"])
            self.assertEqual(decoded["words"][0]["swc_expression"], "LR(中,国)")
            self.assertEqual(decoded["words"][0]["swpc_components"], ["口", "玉"])
            self.assertEqual(decoded["words"][0]["characters"][0]["children"][0]["char"], "口")
            self.assertEqual(decoded["words"][0]["characters"][0]["children"][0]["children"], [])
            self.assertTrue(decoded["words"][0]["decoded"])
            self.assertEqual(decoded["words"][0]["word_structure"], "LR(中,国)")
            json.dumps(decoded, ensure_ascii=False)

    def test_tokenize_prefers_longest_registered_word_and_falls_back_to_characters(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "words.sqlite"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    CREATE TABLE swwc_words (word_id INTEGER PRIMARY KEY, word_text TEXT, swwc_expression TEXT);
                    CREATE TABLE swwc_word_components (word_id INTEGER, position INTEGER, char_text TEXT, hanzi_id INTEGER);
                    INSERT INTO swwc_words VALUES (1, '中国', 'LR');
                    INSERT INTO swwc_words VALUES (2, '中国人', 'LR');
                    """
                )

            tokenizer = ChineseTokenizer(db_path, character_map={})
            self.assertEqual(tokenizer.tokenize("中国人水"), ["中国人", "水"])
            self.assertEqual(tokenizer.tokenize("abc 中国!"), ["中国"])

    def test_decode_character_recurses_until_leaf(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tokenizer = ChineseTokenizer(
                self._empty_database(temp_dir),
                character_map={"明": ["日", "月"], "日": ["一"], "月": ["二"]},
            )

            result = tokenizer.decode_character("明")

            self.assertEqual(result["depth"], 0)
            self.assertEqual([child["char"] for child in result["children"]], ["日", "月"])
            self.assertEqual(result["children"][0]["children"][0]["char"], "一")
            self.assertEqual(result["children"][1]["children"][0]["char"], "二")
            self.assertFalse(result["cycle_detected"])
            self.assertFalse(result["max_depth_reached"])

    def test_decode_character_stops_cycles(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tokenizer = ChineseTokenizer(
                self._empty_database(temp_dir),
                character_map={"甲": ["乙"], "乙": ["甲"]},
            )

            result = tokenizer.decode_character("甲")

            cycle_node = result["children"][0]["children"][0]
            self.assertEqual(cycle_node["char"], "甲")
            self.assertTrue(cycle_node["cycle_detected"])
            self.assertEqual(cycle_node["children"], [])

    def test_decode_character_respects_max_depth(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            tokenizer = ChineseTokenizer(
                self._empty_database(temp_dir),
                character_map={"甲": ["乙"], "乙": ["丙"], "丙": ["丁"]},
            )

            result = tokenizer.decode_character("甲", max_depth=1)

            self.assertEqual(result["children"][0]["depth"], 1)
            self.assertTrue(result["children"][0]["max_depth_reached"])
            self.assertEqual(result["children"][0]["children"], [])

    def test_loads_word_structures_and_code_map_from_database(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "full.sqlite"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (
                        code_id INTEGER PRIMARY KEY,
                        component_char TEXT,
                        code_unit TEXT
                    );
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    CREATE TABLE bnf_structures (hanzi_id INTEGER, bnf_structure TEXT);
                    CREATE TABLE swwc_words (
                        word_id INTEGER PRIMARY KEY,
                        word_text TEXT,
                        swwc_expression TEXT
                    );
                    CREATE TABLE swwc_word_components (
                        word_id INTEGER,
                        position INTEGER,
                        char_text TEXT,
                        hanzi_id INTEGER
                    );
                    INSERT INTO hanzi VALUES (1, '明');
                    INSERT INTO hanzi VALUES (2, '雨');
                    INSERT INTO swpc_code VALUES (10, ' 日 ', ' L ');
                    INSERT INTO swpc_code VALUES (11, '月', 'R');
                    INSERT INTO swpc_code VALUES (12, NULL, NULL);
                    INSERT INTO hanzi_swpc VALUES (1, 10, 1);
                    INSERT INTO hanzi_swpc VALUES (1, 10, 2);
                    INSERT INTO bnf_structures VALUES (1, '{"op":"LR","l":{"v":"L"},"r":{"v":"R"}}');
                    INSERT INTO bnf_structures VALUES (2, 'invalid-json');
                    INSERT INTO swwc_words VALUES (1, '明雨', 'not-json');
                    INSERT INTO swwc_words VALUES (2, '', NULL);
                    INSERT INTO swwc_word_components VALUES (1, 1, '明', 1);
                    INSERT INTO swwc_word_components VALUES (1, 2, '明', 1);
                    INSERT INTO swwc_word_components VALUES (1, 3, '雨', 2);
                    """
                )

            tokenizer = ChineseTokenizer(db_path)
            decoded = tokenizer.decode_word("明雨")

            self.assertEqual(tokenizer.character_map, {"明": ["日"], "雨": []})
            self.assertEqual(tokenizer.code_map, {"L": "日", "R": "月"})
            self.assertEqual(tokenizer.word_map["明雨"]["chars"], ["明", "雨"])
            self.assertEqual(tokenizer.word_map["明雨"]["hanzi_ids"], [1, 2])
            self.assertEqual(decoded["word_structure"], "not-json")
            self.assertEqual(
                decoded["characters"][0]["swpc_structure"]["l"],
                {"v": {"code": "L", "char": "日"}},
            )
            self.assertEqual(
                decoded["characters"][0]["structure_tree"]["children"][1]["node"],
                {"type": "component", "code": "R", "char": "月"},
            )
            self.assertIsNone(decoded["characters"][1]["swpc_structure"])

    def test_missing_database_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Banco SWPC"):
            ChineseTokenizer(Path("/tmp/database-that-does-not-exist.sqlite"))

    def test_current_app_exports_organized_services(self) -> None:
        self.assertTrue(callable(DatasetService))
        self.assertTrue(callable(ModelTrainingService))

    def test_cli_prints_requested_word_level_json(self) -> None:
        db_path = Path("mapping.sqlite")
        decoded = {
            "character_level": [{"char": "中"}],
            "word_level": [{"word": "中国"}],
        }
        stdout = StringIO()
        with (
            patch("sys.argv", ["tokenizer", "--db", str(db_path), "--level", "word", "中国"]),
            patch("src.app_ia.tokenizer.ChineseTokenizer") as tokenizer_class,
            redirect_stdout(stdout),
        ):
            tokenizer_class.return_value.decode.return_value = decoded
            main()

        tokenizer_class.assert_called_once_with(db_path)
        tokenizer_class.return_value.decode.assert_called_once_with("中国")
        self.assertEqual(json.loads(stdout.getvalue()), {"word": "中国"})

    def test_cli_token_example_dispatches_to_exporter(self) -> None:
        output_dir = Path("generated")
        result = {"count": 10, "output_dir": str(output_dir), "index": "generated/index.json"}
        stdout = StringIO()
        with (
            patch("sys.argv", ["tokenizer", "--token_example", "--tokenized-output", str(output_dir)]),
            patch("src.app_ia.tokenized_example_exporter.export_examples", return_value=result) as export,
            redirect_stdout(stdout),
        ):
            main()

        export.assert_called_once()
        args, kwargs = export.call_args
        self.assertEqual(args[1], output_dir)
        self.assertEqual(kwargs, {"count": 10})
        self.assertIn("Exemplos tokenizados salvos: 10", stdout.getvalue())

    def test_cli_requires_a_phrase_or_token_example(self) -> None:
        with patch("sys.argv", ["tokenizer"]):
            with self.assertRaises(SystemExit) as error:
                main()

        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
