from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.app_ia.tokenizer import ChineseTokenizer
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

    def test_missing_database_raises_clear_error(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "Banco SWPC"):
            ChineseTokenizer(Path("/tmp/database-that-does-not-exist.sqlite"))

    def test_current_app_exports_organized_services(self) -> None:
        self.assertTrue(callable(DatasetService))
        self.assertTrue(callable(ModelTrainingService))


if __name__ == "__main__":
    unittest.main()
