"""Testes de regressão e unitários para a geração da gramática SWPC e utilitários."""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import xgrammar as xgr

from src.app_legados.app_com_swpc import (
    FALLBACK_TERMINALS,
    build_core_ebnf,
    build_ebnf_from_db,
    build_ollama_payload,
    ensure_ollama_available,
    extract_structure_from_content,
    format_experiment_error,
    generate_with_ollama,
    load_terminals_from_db,
    resolve_db_path,
    sanitize_rule_name,
    terminals_for_run,
    validate_structure,
)
from src.app_legados import app_com_swpc
from src.app_legados.app_xgrammar_swpc import create_parser, resolve_hanzi_rule


class SwpcGrammarTest(unittest.TestCase):
    def test_versioned_grammar_is_accepted_by_xgrammar(self) -> None:
        grammar_path = Path("assets/grammar/swpc.bnf")
        xgr.Grammar.from_ebnf(grammar_path.read_text(encoding="utf-8"))

    def test_hanzi_rule_can_be_selected_for_constrained_generation(self) -> None:
        grammar = Path("assets/grammar/swpc.bnf").read_text(encoding="utf-8")
        self.assertEqual(resolve_hanzi_rule(grammar, "水"), "HANZI_451")

    def test_hanzi_rule_raises_value_error_for_missing_char(self) -> None:
        grammar = Path("assets/grammar/swpc.bnf").read_text(encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            resolve_hanzi_rule(grammar, "ã")
        self.assertIn("não possui uma regra HANZI", str(ctx.exception))

    def test_missing_database_uses_valid_fallback_terminals(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            terminals = terminals_for_run(Path(directory) / "swpc_bnf.sqlite")

        self.assertEqual(terminals, list(FALLBACK_TERMINALS))
        self.assertTrue(validate_structure("TB(水,木)", set(terminals)))

    def test_core_grammar_generated_from_fallback_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            grammar = build_core_ebnf(
                list(FALLBACK_TERMINALS), Path(directory) / "swpc_core.bnf"
            )

        xgr.Grammar.from_ebnf(grammar)

    def test_validator_accepts_terminals_and_nested_structures(self) -> None:
        terminals = set(FALLBACK_TERMINALS)
        valid_structures = (
            "水",
            "LR(水,木)",
            "TB(雨,日)",
            "TMB(目,口,水)",
            "LR(TB(水,木),TMB(雨,日,口))",
        )

        for structure in valid_structures:
            with self.subTest(structure=structure):
                self.assertTrue(validate_structure(structure, terminals))

    def test_validator_rejects_malformed_or_unknown_structures(self) -> None:
        terminals = set(FALLBACK_TERMINALS)
        invalid_structures = (
            "火",
            "LR(水)",
            "TB(水,木,雨)",
            "TMB(水,木)",
            "LR(水,TB(木,日)",
            "LR(水,木))",
            "INVALID(水,木)",
        )

        for structure in invalid_structures:
            with self.subTest(structure=structure):
                self.assertFalse(validate_structure(structure, terminals))

    def test_validator_handles_nested_commas_and_whitespace(self) -> None:
        terminals = {"水", "木", "雨", "日", "口"}

        self.assertTrue(validate_structure("  LR( TB(水,木) , TMB(雨,日,口) ) ", terminals))
        self.assertFalse(validate_structure("LR(水,,木)", terminals))
        self.assertFalse(validate_structure("LR(水,木,雨)", terminals))

    def test_experiment_errors_are_compact(self) -> None:
        error = RuntimeError("falha principal\n" + "detalhe " * 200)

        result = format_experiment_error(error)

        self.assertEqual(result["error_type"], "RuntimeError")
        self.assertEqual(result["error"], "falha principal")
        self.assertLessEqual(len(result["error"]), 500)

    def test_ollama_payload_limits_the_generated_response(self) -> None:
        payload = build_ollama_payload("Estruture água", set(FALLBACK_TERMINALS))

        self.assertFalse(payload["stream"])
        self.assertEqual(payload["options"]["temperature"], 0)
        self.assertGreater(payload["options"]["num_predict"], 0)
        self.assertIn("água", payload["messages"][1]["content"])

    def test_generator_normalizes_names_and_merges_redefinitions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "swpc.sqlite"
            grammar_path = Path(directory) / "swpc.bnf"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE swpc_code (code_unit TEXT, component_char TEXT);
                    CREATE TABLE macro_units (mu_name TEXT, unit_json TEXT);
                    CREATE TABLE bnf_structures (hanzi_id INTEGER, bnf_structure TEXT);
                    CREATE TABLE hanzi (hanzi_id INTEGER, character_char TEXT);
                    """
                )
                connection.execute("INSERT INTO swpc_code VALUES (?, ?)", ("Tp↓", "⺮"))
                connection.execute(
                    "INSERT INTO macro_units VALUES (?, ?)",
                    ("Tp↓", json.dumps({"v": "水"}, ensure_ascii=False)),
                )
                connection.execute(
                    "INSERT INTO bnf_structures VALUES (?, ?)",
                    (1, json.dumps({"v": "Tp↓"}, ensure_ascii=False)),
                )
                connection.execute("INSERT INTO hanzi VALUES (?, ?)", (1, "竹"))

            grammar = build_ebnf_from_db(db_path, grammar_path)

            self.assertIn('Tp_u2193_ ::= ( "⺮" ) | ( "水" )', grammar)
            self.assertEqual(grammar.count("Tp_u2193_ ::="), 1)
            xgr.Grammar.from_ebnf(grammar)

    def test_generator_covers_nested_node_shapes_and_rule_name_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "swpc.sqlite"
            grammar_path = Path(directory) / "swpc.bnf"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE swpc_code (code_unit TEXT, component_char TEXT);
                    CREATE TABLE macro_units (mu_name TEXT, unit_json TEXT);
                    CREATE TABLE bnf_structures (hanzi_id INTEGER, bnf_structure TEXT);
                    CREATE TABLE hanzi (hanzi_id INTEGER, character_char TEXT);
                    """
                )
                connection.executemany(
                    "INSERT INTO swpc_code VALUES (?, ?)",
                    [("a-b", "木"), ("a_u002d_b", "目"), ("9", "水")],
                )
                connection.executemany(
                    "INSERT INTO macro_units VALUES (?, ?)",
                    [
                        ("a-b", json.dumps({"v": "木"}, ensure_ascii=False)),
                        ("reference", json.dumps({"v": "$a-b"}, ensure_ascii=False)),
                        ("sequence", json.dumps({"op": "LR", "args": ["木", {"v": "a-b"}]}, ensure_ascii=False)),
                        ("delimited", json.dumps({"op": "TB", "t": "雨", "b": "日", "delim": ","}, ensure_ascii=False)),
                        ("unknown_op", json.dumps({"op": "OTHER", "b": "水", "t": "口"}, ensure_ascii=False)),
                        ("plain_mapping", json.dumps({"l": "人"}, ensure_ascii=False)),
                        ("number", json.dumps(7)),
                        ("empty", "null"),
                    ],
                )
                connection.executemany(
                    "INSERT INTO bnf_structures VALUES (?, ?)",
                    [
                        (1, json.dumps({"op": "TMB", "args": ["水", "木", "日"]}, ensure_ascii=False)),
                        (2, "not-json"),
                        (3, "null"),
                    ],
                )
                connection.executemany(
                    "INSERT INTO hanzi VALUES (?, ?)",
                    [(1, "竹"), (2, None), (3, "空")],
                )

            with patch.object(xgr.Grammar, "from_ebnf"):
                grammar = build_ebnf_from_db(db_path, grammar_path)

            self.assertIn('a_u002d_b ::= ( "木" ) | ( "木" )', grammar)
            self.assertIn('a_u002d_b_2 ::= "目"', grammar)
            self.assertIn('rule_9 ::= "水"', grammar)
            self.assertIn("reference ::= a_u002d_b", grammar)
            self.assertIn('sequence ::= ( "木" a_u002d_b )', grammar)
            self.assertIn('delimited ::= ( "雨" "," "日" )', grammar)
            self.assertIn('unknown_op ::= ( "水" "口" )', grammar)
            self.assertIn('plain_mapping ::= "人"', grammar)
            self.assertIn('number ::= "7"', grammar)
            self.assertIn('HANZI_1 ::= ( "水" "木" "日" )', grammar)
            self.assertIn('HANZI_2 ::= "not-json"', grammar)
            self.assertNotIn("HANZI_3 ::=", grammar)
            self.assertIn("# HANZI_1 = 竹", grammar)
            self.assertTrue(grammar_path.is_file())

    def test_generator_rejects_unprocessable_macro_and_invalid_grammar(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "swpc.sqlite"
            grammar_path = Path(directory) / "swpc.bnf"
            with sqlite3.connect(db_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE swpc_code (code_unit TEXT, component_char TEXT);
                    CREATE TABLE macro_units (mu_name TEXT, unit_json TEXT);
                    CREATE TABLE bnf_structures (hanzi_id INTEGER, bnf_structure TEXT);
                    CREATE TABLE hanzi (hanzi_id INTEGER, character_char TEXT);
                    INSERT INTO macro_units VALUES ('broken', '{"v": []}');
                    """
                )
            with self.assertRaisesRegex(ValueError, "Erro ao analisar macro_unit broken"):
                build_ebnf_from_db(db_path, grammar_path)

            with sqlite3.connect(db_path) as connection:
                connection.execute("DELETE FROM macro_units")
                connection.execute("INSERT INTO swpc_code VALUES ('unit', '水')")
            with patch.object(xgr.Grammar, "from_ebnf", side_effect=ValueError("invalid")):
                with self.assertRaisesRegex(ValueError, "não é aceita pelo XGrammar"):
                    build_ebnf_from_db(db_path, grammar_path)

    def test_extract_structure_tolerates_truncation_and_formatting(self) -> None:
        # JSON válido padrão
        self.assertEqual(extract_structure_from_content('{"structure": "水"}'), "水")

        # JSON dentro de bloco markdown
        self.assertEqual(
            extract_structure_from_content('```json\n{"structure": "TB(雨,日)"}\n```'),
            "TB(雨,日)",
        )

        # JSON truncado por limite de tokens (sem fechar aspas/chaves)
        self.assertEqual(
            extract_structure_from_content('{\n  "structure": "LR(木,目)'),
            "LR(木,目)",
        )

        # JSON truncado com sequência unicode quebrada
        self.assertEqual(
            extract_structure_from_content('{\n  "structure": "LR(木,\\u67'),
            "LR(木,",
        )

        # Conteúdo sem chave structure levanta ValueError
        with self.assertRaises(ValueError):
            extract_structure_from_content("resposta sem padrao json")

    def test_sanitize_rule_name(self) -> None:
        self.assertEqual(sanitize_rule_name("STANDARD_RULE_1"), "STANDARD_RULE_1")
        self.assertEqual(sanitize_rule_name("Tp↓"), "Tp_u2193_")
        self.assertEqual(sanitize_rule_name(""), "RULE")
        self.assertEqual(sanitize_rule_name(None), "RULE")

    def test_load_terminals_from_db_and_terminals_for_run(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            missing_db = base / "non_existent.sqlite"
            with self.assertRaises(FileNotFoundError):
                load_terminals_from_db(missing_db)

            db_path = base / "valid.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.execute("CREATE TABLE swpc_code (code_id INTEGER, component_char TEXT);")
                conn.execute("INSERT INTO swpc_code VALUES (1, '水'), (2, '木'), (3, '水');")

            terminals = load_terminals_from_db(db_path)
            self.assertEqual(terminals, ["水", "木"])

            # Teste com terminals_for_run usando banco existente
            run_terminals = terminals_for_run(db_path)
            self.assertEqual(run_terminals, ["水", "木"])

            # Teste com banco vazio levantando ValueError
            empty_db = base / "empty.sqlite"
            with sqlite3.connect(empty_db) as conn:
                conn.execute("CREATE TABLE swpc_code (code_id INTEGER, component_char TEXT);")
            with self.assertRaises(ValueError):
                load_terminals_from_db(empty_db)

    def test_resolve_db_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            data_dir = base / "assets" / "data"
            data_dir.mkdir(parents=True)

            # Sem arquivo criado -> default
            default_path = resolve_db_path(base)
            self.assertEqual(default_path.parent, data_dir)
            self.assertEqual(default_path.name, "swpc_bnf_db.sqlite")

            # Com env var customizada
            with patch.dict(os.environ, {"SWPC_DB_FILENAME": "custom_name.sqlite"}):
                env_path = resolve_db_path(base)
                self.assertEqual(env_path.parent, data_dir)
                self.assertEqual(env_path.name, "custom_name.sqlite")

            # Com swpc_bnf_db.sqlite presente
            (data_dir / "swpc_bnf_db.sqlite").write_text("", encoding="utf-8")
            found_path = resolve_db_path(base)
            self.assertEqual(found_path.name, "swpc_bnf_db.sqlite")
            self.assertEqual(found_path.parent, data_dir)

    def test_ensure_ollama_available_accepts_model_and_reports_unavailable_states(self) -> None:
        available_response = MagicMock()
        available_response.__enter__.return_value.read.return_value = json.dumps(
            {"models": [{"name": "llama3.1:8b"}]}
        ).encode("utf-8")
        with patch("src.app_legados.app_com_swpc.urlopen", return_value=available_response):
            ensure_ollama_available()

        missing_model_response = MagicMock()
        missing_model_response.__enter__.return_value.read.return_value = json.dumps(
            {"models": [{"name": "another-model"}]}
        ).encode("utf-8")
        with patch("src.app_legados.app_com_swpc.urlopen", return_value=missing_model_response):
            with self.assertRaisesRegex(RuntimeError, "não está instalado"):
                ensure_ollama_available()

        with patch(
            "src.app_legados.app_com_swpc.urlopen",
            side_effect=OSError("connection refused"),
        ):
            with self.assertRaisesRegex(RuntimeError, "Ollama indisponível"):
                ensure_ollama_available()

    def test_generate_with_ollama_sends_json_and_validates_structure(self) -> None:
        response = MagicMock()
        response.__enter__.return_value.read.return_value = json.dumps(
            {"message": {"content": '{"structure":"LR(水,木)"}'}}
        ).encode("utf-8")
        with patch("src.app_legados.app_com_swpc.urlopen", return_value=response) as open_url:
            generated = generate_with_ollama("analise 水", {"水", "木"})

        request = open_url.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(request.method, "POST")
        self.assertEqual(generated, {"structure": "LR(水,木)", "valid_swpc": True})
        self.assertFalse(payload["stream"])
        self.assertIn("analise 水", payload["messages"][1]["content"])

    def test_experiment_main_processes_prompts_and_saves_successes_and_errors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            database = base / "mapping.sqlite"
            database.touch()
            output_dir = base / "output"
            output_file = output_dir / "results.json"
            generated = [{"structure": "水", "valid_swpc": True}]
            outcomes = generated + [RuntimeError("temporary model error")] + generated * 8
            with (
                patch.object(app_com_swpc, "DB_PATH", database),
                patch.object(app_com_swpc, "CORE_GRAMMAR_PATH", base / "core.bnf"),
                patch.object(app_com_swpc, "OUT_GRAMMAR_PATH", base / "swpc.bnf"),
                patch.object(app_com_swpc, "OUT_DIR", output_dir),
                patch.object(app_com_swpc, "OUT_FILE", output_file),
                patch.object(app_com_swpc, "terminals_for_run", return_value=["水"]),
                patch.object(app_com_swpc, "build_core_ebnf") as build_core,
                patch.object(app_com_swpc, "build_ebnf_from_db") as build_full,
                patch.object(app_com_swpc, "ensure_ollama_available") as ensure_available,
                patch.object(app_com_swpc, "generate_with_ollama", side_effect=outcomes) as generate,
            ):
                app_com_swpc.main()

            build_core.assert_called_once_with(["水"], base / "core.bnf")
            build_full.assert_called_once_with(database, base / "swpc.bnf")
            ensure_available.assert_called_once()
            self.assertEqual(generate.call_count, len(app_com_swpc.PROMPTS))
            saved = json.loads(output_file.read_text(encoding="utf-8"))
            self.assertEqual(len(saved), len(app_com_swpc.PROMPTS))
            self.assertEqual(saved[0]["valid_swpc"], True)
            self.assertEqual(saved[1]["error_type"], "RuntimeError")
            self.assertIn("temporary model error", saved[1]["error"])

    def test_experiment_main_uses_grammar_fallback_when_database_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            fallback_grammar = base / "assets" / "grammar" / "grammar.ebnf"
            fallback_grammar.parent.mkdir(parents=True)
            fallback_grammar.write_text('root ::= "水"\n', encoding="utf-8")
            output_dir = base / "output"
            output_file = output_dir / "results.json"
            with (
                patch.object(app_com_swpc, "BASE_DIR", base),
                patch.object(app_com_swpc, "DB_PATH", base / "missing.sqlite"),
                patch.object(app_com_swpc, "CORE_GRAMMAR_PATH", base / "core.bnf"),
                patch.object(app_com_swpc, "OUT_DIR", output_dir),
                patch.object(app_com_swpc, "OUT_FILE", output_file),
                patch.object(app_com_swpc, "terminals_for_run", return_value=["水"]),
                patch.object(app_com_swpc, "build_core_ebnf") as build_core,
                patch.object(app_com_swpc, "ensure_ollama_available"),
                patch.object(
                    app_com_swpc,
                    "generate_with_ollama",
                    return_value={"structure": "水", "valid_swpc": True},
                ),
            ):
                app_com_swpc.main()

            build_core.assert_called_once_with(["水"], base / "core.bnf")
            self.assertTrue(output_file.is_file())

    def test_xgrammar_swpc_cli_parser(self) -> None:
        parser = create_parser()
        args = parser.parse_args(["--hanzi", "水", "--max-new-tokens", "64"])
        self.assertEqual(args.hanzi, "水")
        self.assertEqual(args.max_new_tokens, 64)
        self.assertEqual(args.model, "TinyLlama/TinyLlama-1.1B-Chat-v1.0")


if __name__ == "__main__":
    unittest.main()
