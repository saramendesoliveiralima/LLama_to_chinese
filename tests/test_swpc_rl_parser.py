"""Testes unitários para o parser RL SWPC (app_rl_swpc_parser.py)."""

from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.app_ia.training_pipeline import resolve_round_source_model
from src.app_legados import app_rl_swpc_parser
from src.app_legados.app_rl_swpc_parser import (
    PolicyGradientAgent,
    _safe_relative_path,
    analyze_word_candidates,
    build_xgrammar_constraint,
    export_parser_result,
    main,
    load_swpc_character_map,
    load_swpc_word_map,
    parse_training_documents,
    read_text_file,
    score_candidate_sequence,
    tokenise_chinese_text,
    validate_candidate_with_grammar,
    xgrammar_available,
)


def create_mock_rl_db(db_path: Path) -> None:
    """Cria um banco SQLite com tabelas de hanzi e swwc para testes de parsing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE hanzi (
                hanzi_id INTEGER PRIMARY KEY,
                character_char TEXT
            );
            CREATE TABLE swpc_code (
                code_id INTEGER PRIMARY KEY,
                component_char TEXT
            );
            CREATE TABLE hanzi_swpc (
                hanzi_id INTEGER,
                code_id INTEGER,
                position INTEGER
            );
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

            INSERT INTO hanzi (hanzi_id, character_char) VALUES (1, '水'), (2, '木');
            INSERT INTO swpc_code (code_id, component_char) VALUES (10, '水'), (20, '木');
            INSERT INTO hanzi_swpc (hanzi_id, code_id, position) VALUES (1, 10, 1), (2, 20, 1);

            INSERT INTO swwc_words (word_id, word_text, swwc_expression) VALUES (1, '水木', 'LR(水,木)');
            INSERT INTO swwc_word_components (word_id, position, char_text, hanzi_id)
            VALUES (1, 1, '水', 1), (1, 2, '木', 2);
            """
        )


class SwpcRlParserTest(unittest.TestCase):
    def test_read_text_file_normalizes_and_strips(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "sample.txt"
            file_path.write_text("\ufeff  水木清华 \r\n\n ", encoding="utf-8")

            normalized = read_text_file(file_path)
            self.assertEqual(normalized, "水木清华")

    def test_load_swpc_character_map_success_and_error(self) -> None:
        missing_db = Path("/path/does/not/exist.sqlite")
        with self.assertRaises(FileNotFoundError):
            load_swpc_character_map(missing_db)

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "test.sqlite"
            create_mock_rl_db(db_path)

            char_map = load_swpc_character_map(db_path)
            self.assertIn("水", char_map)
            self.assertEqual(char_map["水"], ["水"])
            self.assertIn("木", char_map)
            self.assertEqual(char_map["木"], ["木"])

    def test_load_swpc_word_map_success_and_error(self) -> None:
        missing_db = Path("/path/does/not/exist.sqlite")
        with self.assertRaises(FileNotFoundError):
            load_swpc_word_map(missing_db)

        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "test.sqlite"
            create_mock_rl_db(db_path)

            word_map = load_swpc_word_map(db_path)
            self.assertIn("水木", word_map)
            self.assertEqual(word_map["水木"]["chars"], ["水", "木"])
            self.assertEqual(word_map["水木"]["expression"], "LR(水,木)")

    def test_tokenise_chinese_text(self) -> None:
        text = "Hello 世界 123 测试！"
        tokens = tokenise_chinese_text(text)
        self.assertEqual(tokens, ["世界", "测试"])

        empty_tokens = tokenise_chinese_text("No chinese here 123.")
        self.assertEqual(empty_tokens, [])

    def test_score_candidate_sequence(self) -> None:
        features = {
            "coverage": 1.0,
            "grammar_validity": 1.0,
            "cohesion": 0.8,
        }
        score = score_candidate_sequence(features)
        self.assertTrue(0.0 < score <= 1.0)

        # Testa com features zeradas e faltantes
        zero_score = score_candidate_sequence({})
        self.assertEqual(zero_score, 0.0)

    def test_policy_gradient_agent_policy_and_update(self) -> None:
        agent = PolicyGradientAgent(learning_rate=0.1)
        features = {"coverage": 1.0, "grammar_validity": 0.8, "cohesion": 0.5}

        policy_weights = agent.policy(features)
        self.assertIn("coverage", policy_weights)
        self.assertTrue(0.0 <= policy_weights["coverage"] <= 1.0)

        before = dict(agent.weights)
        agent.update(features, reward=1.0)
        after = agent.weights

        # Com recompensa 1.0 (maior que baseline 0.5), os pesos sobem
        self.assertGreater(after["coverage"], before["coverage"])

    def test_analyze_word_candidates(self) -> None:
        swpc_map = {"水": ["水"], "木": ["木"]}
        word_map = {"水木": {"chars": ["水", "木"], "expression": "LR(水,木)"}}

        analysis = analyze_word_candidates("水木", swpc_map, word_map)
        self.assertEqual(analysis["word"], "水木")
        self.assertEqual(analysis["chars"], ["水", "木"])
        self.assertEqual(analysis["coverage"], 1.0)
        self.assertEqual(analysis["expression"], "LR(水,木)")
        self.assertTrue(analysis["has_word_mapping"])

        unmapped = analyze_word_candidates("未知", swpc_map, word_map)
        self.assertEqual(unmapped["coverage"], 0.0)
        self.assertFalse(unmapped["has_word_mapping"])

    def test_grammar_validation_and_xgrammar_helpers(self) -> None:
        self.assertIsInstance(xgrammar_available(), bool)

        # Sem restrição
        self.assertEqual(validate_candidate_with_grammar("LR(水,木)", None), 0.0)
        self.assertEqual(validate_candidate_with_grammar("", {"compiled": "mock"}), 0.0)

        # Com mock de restrição
        constraint = {"compiled": "mock"}
        self.assertEqual(validate_candidate_with_grammar("LR(水,木)", constraint), 1.0)
        self.assertEqual(validate_candidate_with_grammar("TB(水,木)", constraint), 1.0)
        self.assertEqual(validate_candidate_with_grammar("TMB(水,木,日)", constraint), 1.0)
        self.assertEqual(validate_candidate_with_grammar("OTHER(水)", constraint), 0.5)

    def test_build_xgrammar_constraint_handles_unavailable_empty_and_compilation_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            grammar_path = Path(temp_dir) / "grammar.ebnf"
            with patch.object(app_rl_swpc_parser, "xgr", None):
                self.assertIsNone(build_xgrammar_constraint(grammar_path))

            with patch.object(app_rl_swpc_parser, "xgr", SimpleNamespace()):
                self.assertIsNone(build_xgrammar_constraint(grammar_path))
                grammar_path.write_text(" \n", encoding="utf-8")
                self.assertIsNone(build_xgrammar_constraint(grammar_path))
                grammar_path.write_text('root ::= "水"\n', encoding="utf-8")

                tokenizer_info = SimpleNamespace(from_huggingface=lambda *args, **kwargs: "tokenizer")

                class Compiler:
                    def __init__(self, tokenizer):
                        self.tokenizer = tokenizer

                    def compile_grammar(self, grammar):
                        return ("compiled", grammar)

                fake_xgrammar = SimpleNamespace(
                    TokenizerInfo=tokenizer_info,
                    GrammarCompiler=Compiler,
                )
                with patch.object(app_rl_swpc_parser, "xgr", fake_xgrammar):
                    constraint = build_xgrammar_constraint(grammar_path)
                self.assertEqual(constraint["compiled"], ("compiled", 'root ::= "水"\n'))

                failing_xgrammar = SimpleNamespace(
                    TokenizerInfo=tokenizer_info,
                    GrammarCompiler=Mock(side_effect=RuntimeError("compile error")),
                )
                with patch.object(app_rl_swpc_parser, "xgr", failing_xgrammar):
                    failed = build_xgrammar_constraint(grammar_path)
                self.assertIsNone(failed["compiled"])

    def test_parse_training_documents_handles_text_without_chinese(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_dir = base / "training"
            training_dir.mkdir()
            (training_dir / "ascii.txt").write_text("plain text 123", encoding="utf-8")
            (training_dir / "mixed.txt").write_text("水abc", encoding="utf-8")
            db_path = base / "swpc.sqlite"
            create_mock_rl_db(db_path)

            records = parse_training_documents(
                training_dir=training_dir,
                db_path=db_path,
                grammar_path=None,
                agent=PolicyGradientAgent(),
            )

            self.assertEqual([record["source_file"] for record in records], ["ascii.txt", "mixed.txt"])
            self.assertEqual(records[0]["chars"], [])
            self.assertEqual(records[0]["words"], [])
            self.assertEqual(records[0]["features"]["coverage"], 0.0)
            self.assertEqual(records[0]["grammar_validity"], 0.0)
            self.assertEqual(records[1]["chars"], ["水"])

    def test_safe_relative_path(self) -> None:
        base = Path("/root/base")
        sub = base / "child" / "file.txt"
        self.assertEqual(_safe_relative_path(sub, base), "child/file.txt")

        external = Path("/external/other.txt")
        self.assertEqual(_safe_relative_path(external, base), str(external))

    def test_parse_training_documents_and_export_result(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_dir = base / "training"
            training_dir.mkdir()
            (training_dir / "sample.txt").write_text("水木", encoding="utf-8")
            (training_dir / "empty.txt").write_text("", encoding="utf-8")

            db_path = base / "swpc.sqlite"
            create_mock_rl_db(db_path)

            missing_dir = base / "missing"
            with self.assertRaises(FileNotFoundError):
                parse_training_documents(training_dir=missing_dir, db_path=db_path)

            records = parse_training_documents(
                training_dir=training_dir,
                db_path=db_path,
                grammar_path=None,
            )

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["source_file"], "sample.txt")
            self.assertEqual(records[0]["chars"], ["水", "木"])
            self.assertEqual(len(records[0]["words"]), 1)
            self.assertIn("reward", records[0])

            # Exporta resultado
            out_file = base / "output.json"
            export_info = export_parser_result(records, output_path=out_file)
            self.assertTrue(out_file.exists())
            self.assertEqual(export_info["record_count"], 1)

            payload = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(payload["record_count"], 1)

    def test_cli_exports_records_and_handles_empty_input(self) -> None:
        args = [
            "parser",
            "--training-dir",
            "training",
            "--db-path",
            "mapping.sqlite",
            "--grammar-path",
            "grammar.ebnf",
            "--output",
            "result.json",
        ]
        for records in (
            [{"source_file": "sample.txt", "reward": 0.8}],
            [],
        ):
            stdout = StringIO()
            with (
                patch.object(sys, "argv", args),
                patch.object(app_rl_swpc_parser, "parse_training_documents", return_value=records) as parse_documents,
                patch.object(
                    app_rl_swpc_parser,
                    "export_parser_result",
                    return_value={"record_count": len(records), "output_path": "result.json"},
                ) as export_result,
                redirect_stdout(stdout),
            ):
                main()

            parse_documents.assert_called_once()
            export_result.assert_called_once_with(records, output_path=Path("result.json"))
            self.assertIn("Registros processados:", stdout.getvalue())
            self.assertEqual("Primeiro arquivo:" in stdout.getvalue(), bool(records))

    def test_resolve_round_source_model_uses_published_snapshot_tag(self) -> None:
        from src.app_ia.training_pipeline import resolve_round_source_model

        with tempfile.TemporaryDirectory() as temp_dir:
            training_root = Path(temp_dir) / "training_model"
            previous_snapshot = training_root / "snapshots" / "dt1_snapshot"
            previous_snapshot.mkdir(parents=True, exist_ok=True)
            (previous_snapshot / "Modelfile.dt1.snapshot").write_text("FROM llama3.1\n", encoding="utf-8")
            (previous_snapshot / "dt1_snapshot_manifest.json").write_text(
                json.dumps({"ollama_model": "trained-model:dt1"}),
                encoding="utf-8",
            )

            source_model = resolve_round_source_model(training_root, "dt2")
            self.assertEqual(source_model, "trained-model:dt1")

    def test_resolve_round_source_model_never_uses_another_modelfile_as_base(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            training_root = Path(temp_dir) / "training_model"
            previous_snapshot = training_root / "snapshots" / "dt1_snapshot"
            previous_snapshot.mkdir(parents=True, exist_ok=True)
            (previous_snapshot / "Modelfile.dt1.snapshot").write_text("FROM llama3.1\n", encoding="utf-8")

            source_model = resolve_round_source_model(training_root, "dt2")
            self.assertEqual(source_model, "llama3:8b")


if __name__ == "__main__":
    unittest.main()
