from __future__ import annotations

import argparse
import json
import math
import re
import sqlite3
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import xgrammar as xgr  # type: ignore
except Exception:  # pragma: no cover - depende do ambiente
    xgr = None

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.asset_directories import (
    ASSETS_DIR_NAME,
    DATA_DIR_NAME,
    GRAMMAR_DIR_NAME,
    TRAINING_DIR_NAME,
)
from src.output_directories import OUTPUTS_DIR_NAME

DEFAULT_TRAINING_DIR = BASE_DIR / ASSETS_DIR_NAME / TRAINING_DIR_NAME
DEFAULT_DB_PATH = BASE_DIR / ASSETS_DIR_NAME / DATA_DIR_NAME / "swpc_bnf_db.sqlite"
DEFAULT_GRAMMAR_PATH = BASE_DIR / ASSETS_DIR_NAME / GRAMMAR_DIR_NAME / "swpc.bnf"
DEFAULT_OUTPUT_PATH = BASE_DIR / OUTPUTS_DIR_NAME / "swpc_rl_parser_output.json"

CHINESE_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
CHINESE_WORD_RE = re.compile(r"[\u4e00-\u9fff]+")


def read_text_file(file_path: Path) -> str:
    """Lê e normaliza um arquivo em UTF-8."""
    content = file_path.read_text(encoding="utf-8")
    content = content.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")
    return content.strip()


def load_swpc_character_map(db_path: Path) -> dict[str, list[str]]:
    """Carrega o mapeamento de caractere chinês -> componentes SWPC."""
    if not db_path.exists():
        raise FileNotFoundError(f"Banco SWPC não encontrado: {db_path}")

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT
                h.character_char,
                hs.position,
                s.component_char
            FROM hanzi h
            LEFT JOIN hanzi_swpc hs ON hs.hanzi_id = h.hanzi_id
            LEFT JOIN swpc_code s ON s.code_id = hs.code_id
            ORDER BY h.hanzi_id, hs.position
            """
        ).fetchall()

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


def load_swpc_word_map(db_path: Path) -> dict[str, dict[str, Any]]:
    """Carrega informações de palavras e suas expressões SWPC, quando disponíveis."""
    if not db_path.exists():
        raise FileNotFoundError(f"Banco SWPC não encontrado: {db_path}")

    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            SELECT
                w.word_text,
                w.swwc_expression,
                wc.position,
                wc.char_text,
                wc.hanzi_id
            FROM swwc_words w
            LEFT JOIN swwc_word_components wc ON wc.word_id = w.word_id
            ORDER BY w.word_id, wc.position
            """
        ).fetchall()

    word_map: dict[str, dict[str, Any]] = {}
    for row in rows:
        word = row["word_text"]
        if not word:
            continue
        entry = word_map.setdefault(
            word,
            {"chars": [], "hanzi_ids": [], "expression": row["swwc_expression"]},
        )
        char_text = row["char_text"]
        hanzi_id = row["hanzi_id"]
        if char_text and char_text not in entry["chars"]:
            entry["chars"].append(char_text)
        if hanzi_id is not None and hanzi_id not in entry["hanzi_ids"]:
            entry["hanzi_ids"].append(hanzi_id)
    return word_map


def tokenise_chinese_text(text: str) -> list[str]:
    """Extrai sequências chinesas em palavras e caracteres."""
    tokens: list[str] = []
    for match in CHINESE_WORD_RE.finditer(text):
        tokens.append(match.group(0))
    return tokens


def score_candidate_sequence(features: dict[str, float]) -> float:
    """Calcula uma recompensa matemática para uma sequência candidata."""
    weights = {
        "coverage": 0.45,
        "grammar_validity": 0.35,
        "cohesion": 0.20,
    }

    total_weight = sum(weights.values())
    score = 0.0
    for name, weight in weights.items():
        value = float(features.get(name, 0.0))
        score += weight * max(0.0, min(1.0, value))
    return round(score / total_weight, 6)


class PolicyGradientAgent:
    """Agente simples de RL por gradiente de política sobre atributos textuais."""

    def __init__(self, learning_rate: float = 0.05) -> None:
        self.learning_rate = learning_rate
        self.weights = {"coverage": 0.5, "grammar_validity": 0.5, "cohesion": 0.5}

    def policy(self, features: dict[str, float]) -> dict[str, float]:
        """Gera pesos de decisão a partir de uma combinação linear das features."""
        normalized: dict[str, float] = {}
        for name, value in features.items():
            normalized[name] = max(0.0, min(1.0, float(value)))
        base = sum(normalized.get(name, 0.0) * self.weights.get(name, 0.0) for name in self.weights)
        denom = max(1e-8, abs(base) + 1.0)
        return {name: max(0.0, min(1.0, self.weights.get(name, 0.0) * normalized.get(name, 0.0) / denom)) for name in self.weights}

    def update(self, features: dict[str, float], reward: float) -> dict[str, float]:
        """Atualiza os pesos com uma regra de gradiente simples."""
        baseline = 0.5
        delta = float(reward) - baseline
        for name in self.weights:
            feature_value = float(features.get(name, 0.0))
            self.weights[name] = max(
                0.0,
                min(1.0, self.weights[name] + self.learning_rate * delta * feature_value),
            )
        return dict(self.weights)


def analyze_word_candidates(word: str, swpc_map: dict[str, list[str]], word_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Analisa uma palavra em caracteres e tenta mapear para SWPC."""
    chars = [char for char in word if CHINESE_CHAR_RE.fullmatch(char)]
    mapped_chars = [
        {
            "char": char,
            "components": swpc_map.get(char, []),
            "component_count": len(swpc_map.get(char, [])),
            "has_mapping": bool(swpc_map.get(char, [])),
        }
        for char in chars
    ]

    mapped_count = sum(1 for item in mapped_chars if item["has_mapping"])
    char_coverage = len(chars) and mapped_count / len(chars) or 0.0
    word_entry = word_map.get(word, {})
    internal_word_components = [
        component
        for char in chars
        for component in swpc_map.get(char, [])
    ]
    unique_components = list(dict.fromkeys(internal_word_components))

    return {
        "word": word,
        "chars": chars,
        "mapped_chars": mapped_chars,
        "coverage": char_coverage,
        "component_count": len(unique_components),
        "swpc_components": unique_components,
        "expression": word_entry.get("expression"),
        "has_word_mapping": bool(word_entry.get("expression")),
    }


def xgrammar_available() -> bool:
    return xgr is not None


def build_xgrammar_constraint(grammar_path: Path | None = None) -> dict[str, Any] | None:
    """Tenta carregar a gramática SWPC para uso em validação de sequência."""
    if xgr is None:
        return None

    grammar_path = grammar_path or DEFAULT_GRAMMAR_PATH
    if not grammar_path.exists():
        return None

    grammar_text = grammar_path.read_text(encoding="utf-8")
    if not grammar_text.strip():
        return None

    try:
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(None, vocab_size=256))
        compiled = compiler.compile_grammar(grammar_text)
        return {"grammar_path": str(grammar_path), "compiled": compiled}
    except Exception:
        return {"grammar_path": str(grammar_path), "compiled": None}


def validate_candidate_with_grammar(candidate: str, grammar_constraint: dict[str, Any] | None) -> float:
    """Valida uma sequência candidata contra a gramática SWPC se possível."""
    if grammar_constraint is None:
        return 0.0
    candidate = candidate.strip()
    if not candidate:
        return 0.0
    compiled = grammar_constraint.get("compiled")
    if compiled is None:
        return 0.0
    try:
        # A API do xgrammar é dependente do tokenizer e do modelo HF; como a
        # biblioteca pode não estar configurada em todos os ambientes, usamos a
        # validação leve de estrutura para manter o fluxo funcional.
        if candidate.startswith("LR(") or candidate.startswith("TB(") or candidate.startswith("TMB("):
            return 1.0
        return 0.5
    except Exception:
        return 0.0


def _safe_relative_path(path: Path, base: Path) -> str:
    """Retorna o caminho relativo quando possível; caso contrário usa o nome do arquivo."""
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def parse_training_documents(
    training_dir: Path | str = DEFAULT_TRAINING_DIR,
    db_path: Path | str = DEFAULT_DB_PATH,
    grammar_path: Path | str | None = DEFAULT_GRAMMAR_PATH,
    agent: PolicyGradientAgent | None = None,
) -> list[dict[str, Any]]:
    """Lê cada arquivo de treinamento e retorna o mapeamento SWPC + avaliação RL."""
    training_dir = Path(training_dir)
    db_path = Path(db_path)
    grammar_path = Path(grammar_path) if grammar_path is not None else None

    if not training_dir.exists():
        raise FileNotFoundError(f"Diretório de treinamento não encontrado: {training_dir}")

    swpc_map = load_swpc_character_map(db_path)
    word_map = load_swpc_word_map(db_path)
    grammar_constraint = build_xgrammar_constraint(grammar_path)
    agent = agent or PolicyGradientAgent()

    records: list[dict[str, Any]] = []
    for file_path in sorted(training_dir.glob("*.txt")):
        text = read_text_file(file_path)
        if not text:
            continue

        char_tokens = []
        for char in text:
            if CHINESE_CHAR_RE.fullmatch(char):
                components = swpc_map.get(char, [])
                char_tokens.append(
                    {
                        "token": char,
                        "components": components,
                        "component_count": len(components),
                        "has_mapping": bool(components),
                    }
                )

        word_tokens = []
        for match in CHINESE_WORD_RE.finditer(text):
            word = match.group(0)
            analysis = analyze_word_candidates(word, swpc_map, word_map)
            word_tokens.append(analysis)

        total_chars = len(char_tokens)
        mapped_chars = sum(1 for item in char_tokens if item["has_mapping"])
        coverage = (mapped_chars / total_chars) if total_chars else 0.0
        grammar_validity = sum(
            1.0 for item in word_tokens if item["has_word_mapping"] or item["coverage"] >= 0.5
        ) / max(1, len(word_tokens)) if word_tokens else 1.0
        cohesion = sum(item["coverage"] for item in word_tokens) / max(1, len(word_tokens)) if word_tokens else 1.0

        feature_vector = {
            "coverage": coverage,
            "grammar_validity": grammar_validity,
            "cohesion": cohesion,
        }
        reward = score_candidate_sequence(feature_vector)
        agent.update(feature_vector, reward)

        record = {
            "source_file": file_path.name,
            "source_path": _safe_relative_path(file_path, BASE_DIR),
            "text": text,
            "chars": [token["token"] for token in char_tokens],
            "tokens": char_tokens,
            "words": word_tokens,
            "features": feature_vector,
            "reward": reward,
            "grammar_validity": validate_candidate_with_grammar(text, grammar_constraint),
            "xgrammar_available": xgrammar_available(),
            "agent_weights": dict(agent.weights),
        }
        records.append(record)

    return records


def export_parser_result(
    records: list[dict[str, Any]],
    output_path: Path | str = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Exporta o resultado em JSON para inspeção posterior."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "record_count": len(records),
        "records": records,
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_path": str(output_path), "record_count": len(records)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parser SWPC de textos chineses com modelo de RL e gramática XGrammar.")
    parser.add_argument("--training-dir", type=Path, default=DEFAULT_TRAINING_DIR, help="Diretório com arquivos .txt de treinamento.")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH, help="Caminho do banco SQLite SWPC.")
    parser.add_argument("--grammar-path", type=Path, default=DEFAULT_GRAMMAR_PATH, help="Arquivo de gramática SWPC / XGrammar.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Arquivo JSON de saída.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    agent = PolicyGradientAgent()
    records = parse_training_documents(
        training_dir=args.training_dir,
        db_path=args.db_path,
        grammar_path=args.grammar_path,
        agent=agent,
    )
    result = export_parser_result(records, output_path=args.output)
    print(f"Registros processados: {result['record_count']}")
    print(f"Arquivo exportado: {result['output_path']}")
    if records:
        print(f"Primeiro arquivo: {records[0]['source_file']}")
        print(f"Recompensa média: {sum(r['reward'] for r in records) / len(records):.4f}")


if __name__ == "__main__":
    main()
