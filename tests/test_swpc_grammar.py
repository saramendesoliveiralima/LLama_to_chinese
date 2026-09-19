"""Testes de regressão para a geração da gramática SWPC."""

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import xgrammar as xgr

from src.app_ia.app_com_swpc import (
    FALLBACK_TERMINALS,
    build_core_ebnf,
    build_ebnf_from_db,
    build_ollama_payload,
    extract_structure_from_content,
    format_experiment_error,
    terminals_for_run,
    validate_structure,
)
from src.app_ia.app_xgrammar_swpc import resolve_hanzi_rule


class SwpcGrammarTest(unittest.TestCase):
    def test_versioned_grammar_is_accepted_by_xgrammar(self) -> None:
        grammar_path = Path("assets/grammar/swpc.bnf")
        xgr.Grammar.from_ebnf(grammar_path.read_text(encoding="utf-8"))

    def test_hanzi_rule_can_be_selected_for_constrained_generation(self) -> None:
        grammar = Path("assets/grammar/swpc.bnf").read_text(encoding="utf-8")
        self.assertEqual(resolve_hanzi_rule(grammar, "水"), "HANZI_451")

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


if __name__ == "__main__":
    unittest.main()
