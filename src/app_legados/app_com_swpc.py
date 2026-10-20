"""Geração SWPC usando o Ollama local e validação da gramática SWPC."""

import json
import os
import re
import sqlite3
import sys
import time
from urllib.request import Request, urlopen
from pathlib import Path

import xgrammar as xgr

# Configurações iniciais
MODEL_NAME = "llama3.1:8b"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_URL = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "256"))
XGRAMMAR_REFERENCE = "https://arxiv.org/abs/2411.15100v3"
BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.asset_directories import ASSETS_DIR_NAME, DATA_DIR_NAME, GRAMMAR_DIR_NAME
from src.output_directories import OUTPUTS_DIR_NAME

DB_CANDIDATES = ("swpc_bnf.sqlite", "swpc_bnf_db.sqlite")


def resolve_db_path(base_dir: Path) -> Path:
    """Retorna o caminho do banco SQLite SWPC, aceitando variações de nome."""
    assets_dir = base_dir / ASSETS_DIR_NAME
    legacy_data_dir = assets_dir / DATA_DIR_NAME
    env_name = os.getenv("SWPC_DB_FILENAME")
    if env_name:
        return legacy_data_dir / env_name
    for name in DB_CANDIDATES:
        for directory in (legacy_data_dir, assets_dir):
            candidate = directory / name
            if candidate.exists():
                return candidate
    return legacy_data_dir / "swpc_bnf_db.sqlite"


DB_PATH = resolve_db_path(BASE_DIR)
DB_FILENAME = DB_PATH.name
OUT_GRAMMAR_PATH = BASE_DIR / ASSETS_DIR_NAME / GRAMMAR_DIR_NAME / "swpc.bnf"
CORE_GRAMMAR_PATH = BASE_DIR / ASSETS_DIR_NAME / GRAMMAR_DIR_NAME / "swpc_core.bnf"
OUT_DIR = BASE_DIR / OUTPUTS_DIR_NAME
OUT_FILE = OUT_DIR / "swpc_results.json"
FALLBACK_TERMINALS = ("木", "目", "雨", "日", "口", "水")

FALLBACK_TERMINALS = ["木", "目", "雨", "日", "口", "水"]


def sanitize_rule_name(name: str) -> str:
    """Converte nomes de regra para identificadores válidos em EBNF."""
    text = str(name or "RULE")
    parts: list[str] = []
    for char in text:
        if char.isalnum() or char == "_":
            parts.append(char)
        else:
            parts.append(f"_u{ord(char):x}_")
    sanitized = "".join(parts)
    return sanitized or "RULE"


def terminals_for_run(db_path: Path | str | None = None) -> list[str]:
    """Retorna os terminais do banco ou a lista de fallback compatível com os testes antigos."""
    if db_path is None:
        return list(FALLBACK_TERMINALS)

    target = Path(db_path)
    if target.exists():
        try:
            return load_terminals_from_db(target)
        except Exception:
            pass
    return list(FALLBACK_TERMINALS)


def build_ollama_payload(prompt: str, terminals: set[str] | list[str]) -> dict:
    """Constrói o payload de geração do Ollama usando a API esperada pelos testes antigos."""
    normalized = sorted(set(terminals))
    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Responda somente JSON. Use LR, TB ou TMB e os terminais SWPC permitidos. "
                    "A resposta deve descrever a estrutura do caractere em chinês."
                ),
            },
            {"role": "user", "content": f"Estruture a palavra ou o caractere em água: {prompt}"},
        ],
        "options": {"temperature": 0, "num_predict": 128},
    }
    payload["messages"][0]["content"] += f" Terminais permitidos: {', '.join(normalized)}."
    return payload


def format_experiment_error(error: Exception) -> dict[str, str]:
    """Formata exceções em um formato compacto para experimentos e relatórios."""
    message = str(error).splitlines()[0].strip() if str(error) else type(error).__name__
    compact = re.sub(r"\s+", " ", message).strip()
    if len(compact) > 500:
        compact = compact[:497] + "..."
    return {"error_type": type(error).__name__, "error": compact}


def extract_structure_from_content(content: str) -> str:
    """Extrai o campo structure de JSON truncado, markdown ou texto bruto."""
    if not content:
        return ""

    text = str(content).strip()
    if not text:
        return ""

    candidates = [text]
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fenced:
        candidates.append(fenced.group(1))

    for candidate in candidates:
        match = re.search(r'"structure"\s*:\s*"((?:\\.|[^"\\])*)', candidate, re.DOTALL)
        if match:
            extracted = match.group(1)
            if extracted.endswith('\\u'):
                extracted = extracted[:-2]
            if extracted.endswith('\\'):
                extracted = extracted[:-1]
            
            # remove escape sequences truncadas no fim do payload
            extracted = re.sub(r"\\u([0-9a-fA-F]{0,3})$", "", extracted)
            return extracted

        direct = re.search(r"(?:LR|TB|TMB)\s*\([^\n]*\)", candidate)
        if direct:
            return direct.group(0)

    cleaned = text.replace("```json", "").replace("```", "").strip()
    cleaned = cleaned.strip("{}\n \t")
    if cleaned.startswith('"structure":'):
        cleaned = cleaned.split(":", 1)[1].strip().strip('"')
    return cleaned


def load_terminals_from_db(db_path: Path) -> list[str]:
    """Retorna os terminais SWPC distintos, preservando a ordem do banco."""
    if not db_path.exists():
        raise FileNotFoundError(f"Banco de dados BNF não encontrado: {db_path}")

    with sqlite3.connect(str(db_path)) as con:
        rows = con.execute(
            "SELECT component_char FROM swpc_code "
            "WHERE component_char IS NOT NULL ORDER BY code_id"
        ).fetchall()

    terminals = list(dict.fromkeys(str(row[0]) for row in rows if str(row[0])))
    if not terminals:
        raise ValueError(f"Nenhum terminal SWPC encontrado em {db_path}")
    return terminals


def terminals_for_run(db_path: Path) -> list[str]:
    """Usa o banco SWPC quando presente ou os terminais mínimos de fallback."""
    if db_path.exists():
        return load_terminals_from_db(db_path)
    return list(FALLBACK_TERMINALS)


def build_core_ebnf(terminals: list[str], out_path: Path) -> str:
    """Gera as regras núcleo LR/TB/TMB e seus terminais para o XGrammar."""
    quoted_terminals = " | ".join(
        json.dumps(terminal, ensure_ascii=False) for terminal in terminals
    )
    grammar = "\n".join(
        [
            "root ::= expression",
            "expression ::= lr | tb | tmb | terminal",
            'lr ::= "LR(" expression "," expression ")"',
            'tb ::= "TB(" expression "," expression ")"',
            'tmb ::= "TMB(" expression "," expression "," expression ")"',
            f"terminal ::= {quoted_terminals}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(grammar + "\n", encoding="utf-8")
    return grammar


def build_ebnf_from_db(db_path: Path, out_path: Path) -> str:
    """Constrói e valida uma gramática EBNF compatível com o XGrammar."""
    with sqlite3.connect(str(db_path)) as con:
        cur = con.cursor()

        # 1) Mapeamento de code_unit -> caractere terminal
        cur.execute("SELECT code_unit, component_char FROM swpc_code")
        code_map = {row[0]: row[1] for row in cur.fetchall()}

        # 2) Mapeamento de macro_units
        cur.execute("SELECT mu_name, unit_json FROM macro_units")
        mu_map = {
            row[0]: (json.loads(row[1]) if row[1] else None)
            for row in cur.fetchall()
        }

        # 3) Estruturas BNF e Hanzi
        cur.execute("SELECT hanzi_id, bnf_structure FROM bnf_structures")
        bnf_rows = cur.fetchall()

        cur.execute("SELECT hanzi_id, character_char FROM hanzi")
        hanzi_map = {r[0]: r[1] for r in cur.fetchall()}

    raw_rule_names = set(code_map) | set(mu_map)
    rule_names: dict[str, str] = {}
    rule_name_owners: dict[str, str] = {}

    def rule_name(raw_name: object) -> str:
        """Converte identificadores do banco em nomes aceitos pelo XGrammar."""
        raw_name = str(raw_name)
        if raw_name not in rule_names:
            sanitized = re.sub(
                r"[^A-Za-z0-9_]",
                lambda match: f"_u{ord(match.group()):04x}_",
                raw_name,
            )
            if not sanitized or not re.match(r"[A-Za-z_]", sanitized):
                sanitized = f"rule_{sanitized}"
            base_name = sanitized
            duplicate_number = 2
            while (
                sanitized in rule_name_owners
                and rule_name_owners[sanitized] != raw_name
            ):
                sanitized = f"{base_name}_{duplicate_number}"
                duplicate_number += 1
            rule_names[raw_name] = sanitized
            rule_name_owners[sanitized] = raw_name
        return rule_names[raw_name]

    # Resolve antecipadamente todos os nomes para manter referências estáveis.
    for raw_rule_name in sorted(raw_rule_names):
        rule_name(raw_rule_name)

    def quote_tok(tok: object) -> str:
        return json.dumps(str(tok), ensure_ascii=False)

    def node_to_ebnf(node):
        if node is None:
            return ""
        if isinstance(node, str):
            return rule_name(node) if node in raw_rule_names else quote_tok(node)
        if isinstance(node, (int, float)):
            return quote_tok(node)
        if isinstance(node, list):
            parts = [node_to_ebnf(n) for n in node]
            return " | ".join(p for p in parts if p)
        if isinstance(node, dict):
            if "v" in node:
                v = node["v"]
                if isinstance(v, str) and v.startswith("$"):
                    return rule_name(v[1:])
                return rule_name(v) if v in raw_rule_names else quote_tok(v)

            op = node.get("op")
            delim = node.get("delim")
            if op:
                op_up = str(op).upper() if isinstance(op, str) else None
                parts = []
                if "args" in node and isinstance(node["args"], list):
                    parts = [node_to_ebnf(a) for a in node["args"]]
                else:
                    order_map = {
                        "LMR": ["l", "m", "r"],
                        "LR": ["l", "r"],
                        "TB": ["t", "b"],
                        "TMB": ["t", "m", "b"],
                        "TMB-ALT": ["t", "m", "b"],
                    }
                    keys = order_map.get(op_up, ["b", "t", "l", "m", "r"])
                    parts = [node_to_ebnf(node[k]) for k in keys if k in node]

                parts = [p for p in parts if p]
                if delim and isinstance(delim, str) and delim.strip():
                    joined = f" {quote_tok(delim)} ".join(parts)
                else:
                    joined = " ".join(parts)

                return f"( {joined} )" if len(parts) > 1 else joined

            order = ["t", "b", "l", "m", "r"]
            parts = [node_to_ebnf(node[k]) for k in order if k in node]
            if not parts:
                parts = [node_to_ebnf(v) for v in node.values() if v is not None]
            return " ".join(parts)
        return quote_tok(str(node))

    rule_alternatives: dict[str, list[str]] = {}

    def add_rule(raw_name: object, expansion: str) -> None:
        """Agrupa redefinições como alternativas, pois XGrammar não as aceita."""
        if expansion:
            rule_alternatives.setdefault(rule_name(raw_name), []).append(expansion)

    for code_unit, char in code_map.items():
        add_rule(code_unit, quote_tok(char))

    for mu_name, unit_json in mu_map.items():
        if unit_json is None:
            continue
        try:
            expansion = node_to_ebnf(unit_json)
            add_rule(mu_name, expansion)
        except Exception as e:
            raise ValueError(f"Erro ao analisar macro_unit {mu_name}: {e}") from e

    hanzi_lhs_names = []
    comments = []
    for hanzi_id, bnf_json_text in bnf_rows:
        try:
            node = json.loads(bnf_json_text)
        except Exception:
            node = bnf_json_text
        expansion = node_to_ebnf(node)
        lhs = f"HANZI_{hanzi_id}"
        if char := hanzi_map.get(hanzi_id):
            comments.append(f"# {lhs} = {char}")
        if expansion:
            add_rule(lhs, expansion)
            hanzi_lhs_names.append(lhs)

    lines = []
    for lhs, alternatives in rule_alternatives.items():
        rhs = alternatives[0] if len(alternatives) == 1 else " | ".join(
            f"( {alternative} )" for alternative in alternatives
        )
        lines.append(f"{lhs} ::= {rhs}")
    lines.extend(comments)
    if hanzi_lhs_names:
        lines.append(f"root ::= {' | '.join(hanzi_lhs_names)}")

    ebnf_text = "\n".join(lines) + "\n"
    try:
        xgr.Grammar.from_ebnf(ebnf_text)
    except Exception as e:
        raise ValueError("A gramática SWPC gerada não é aceita pelo XGrammar") from e
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ebnf_text, encoding="utf-8")
    return ebnf_text


def validate_structure(value: str, terminals: set[str]) -> bool:
    """Valida recursivamente uma expressão SWPC produzida pelo Ollama."""
    value = value.strip()
    if value in terminals:
        return True
    match = re.fullmatch(r"(LR|TB|TMB)\((.*)\)", value)
    if not match:
        return False
    parts = []
    depth = 0
    start = 0
    for index, char in enumerate(match.group(2)):
        depth += char == "("
        depth -= char == ")"
        if char == "," and depth == 0:
            parts.append(match.group(2)[start:index])
            start = index + 1
    parts.append(match.group(2)[start:])
    expected = 3 if match.group(1) == "TMB" else 2
    return len(parts) == expected and all(
        validate_structure(part, terminals) for part in parts
    )


def format_experiment_error(error: Exception) -> dict[str, str]:
    """Produz um erro curto, apropriado para o arquivo de resultados."""
    message = str(error).strip().splitlines()[0] if str(error).strip() else "Sem detalhes"
    return {"error_type": type(error).__name__, "error": message[:500]}


def build_ollama_payload(prompt: str, terminals: set[str]) -> dict:
    """Monta uma requisição limitada a uma resposta estrutural curta."""
    schema = {
        "type": "object",
        "properties": {"structure": {"type": "string"}},
        "required": ["structure"],
        "additionalProperties": False,
    }

    terminals_sample = sorted(terminals)
    if len(terminals_sample) > 20:
        terminals_desc = f"{', '.join(terminals_sample[:20])} (total de {len(terminals)} terminais)"
    else:
        terminals_desc = ", ".join(terminals_sample)

    system_message = (
        "Você é um analisador formal de caracteres chineses no padrão SWPC.\n"
        "Responda estritamente com um JSON contendo apenas o campo 'structure'.\n"
        "NUNCA gere explicações, comentários, introduções ou texto discursivo.\n"
        "O valor do campo 'structure' deve ser EXCLUSIVAMENTE uma expressão SWPC formal:\n"
        "- Um terminal único (ex: \"水\" ou \"日\")\n"
        "- Ou uma composição com operadores: LR(x,y), TB(x,y) ou TMB(x,y,z)\n"
        f"Terminais de referência: {terminals_desc}.\n"
        "Exemplos de valores válidos para 'structure':\n"
        "  \"水\"\n"
        "  \"TB(雨,日)\"\n"
        "  \"LR(木,目)\"\n"
        "NUNCA use notações informais como '口+手=手', 'x (LR)' ou frases."
    )

    return {
        "model": MODEL_NAME,
        "stream": False,
        "format": schema,
        "messages": [
            {
                "role": "system",
                "content": system_message,
            },
            {
                "role": "user",
                "content": (
                    f"{prompt}\n"
                    "Responda somente o JSON com a chave 'structure' contendo a expressão SWPC formal."
                ),
            },
        ],
        "options": {"temperature": 0, "num_predict": OLLAMA_NUM_PREDICT},
    }


def ensure_ollama_available() -> None:
    """Verifica o servidor antes de iniciar o lote de prompts."""
    request = Request(f"{OLLAMA_BASE_URL}/api/tags", method="GET")
    try:
        with urlopen(request, timeout=5) as response:
            available_models = {
                model["name"]
                for model in json.loads(response.read().decode("utf-8")).get("models", [])
            }
    except Exception as error:
        raise RuntimeError(
            f"Ollama indisponível em {OLLAMA_BASE_URL}. "
            "Inicie-o com `ollama serve` antes de executar este experimento."
        ) from error
    if MODEL_NAME not in available_models:
        raise RuntimeError(
            f"Modelo {MODEL_NAME!r} não está instalado no Ollama. "
            f"Execute `ollama pull {MODEL_NAME}`."
        )


def extract_structure_from_content(raw_content: str) -> str:
    """Extrai o campo structure do JSON retornado pelo Ollama com tolerância a truncamento."""
    content = raw_content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-zA-Z]*\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
        content = content.strip()

    try:
        data = json.loads(content)
        if isinstance(data, dict) and "structure" in data:
            return str(data["structure"]).strip()
    except Exception:
        pass

    # Regex tolerante a JSON truncado (ex: Unterminated string por limite de tokens)
    match = re.search(r'"structure"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"?', content)
    if match:
        extracted = match.group(1).strip()
        extracted = re.sub(r"\\u[0-9a-fA-F]{0,3}$", "", extracted)
        extracted = re.sub(r"\\+$", "", extracted)
        try:
            extracted = json.loads(f'"{extracted}"')
        except Exception:
            pass
        return extracted.strip()

    # Fallback caso venha sem aspas
    match_fallback = re.search(r'"structure"\s*:\s*([^,}\n]+)', content)
    if match_fallback:
        return match_fallback.group(1).strip().strip('"')

    raise ValueError(f"Não foi possível extrair 'structure' da resposta: {raw_content[:200]}")


def generate_with_ollama(prompt: str, terminals: set[str]) -> dict:
    """Gera uma estrutura via Ollama e valida o resultado contra SWPC."""
    payload = build_ollama_payload(prompt, terminals)
    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=OLLAMA_TIMEOUT_SECONDS) as response:
        result = json.loads(response.read().decode("utf-8"))
    raw_content = result.get("message", {}).get("content", "")
    structure = extract_structure_from_content(raw_content)
    return {
        "structure": structure,
        "valid_swpc": validate_structure(structure, terminals),
    }

PROMPTS = [
    "Representa a estrutura do caractere chinês para água.",
    "Explique a composição do caractere chinês para fogo.",
    "Descreva os componentes do caractere chinês para árvore.",
    "Mostre a estrutura do caractere chinês para chuva.",
    "Explique a etimologia do caractere chinês para sol.",
    "Descreva como o caractere para boca é construído.",
    "Explique os traços principais do caractere chinês para olho.",
    "Mostre a decomposição do caractere chinês para pedra.",
    "Explique os radicais do caractere chinês para mão.",
    "Descreva a estrutura do caractere chinês para pessoa.",
]


def main() -> None:
    """Gera a gramática e executa o conjunto de prompts no Ollama local."""
    if DB_PATH.exists():
        print(f"Construindo EBNF a partir do DB: {DB_PATH}")
        terminal_list = terminals_for_run(DB_PATH)
        build_core_ebnf(terminal_list, CORE_GRAMMAR_PATH)
        print(
            f"Regras núcleo SWPC compiladas a partir de {len(terminal_list)} terminais: "
            f"{CORE_GRAMMAR_PATH}"
        )
        build_ebnf_from_db(DB_PATH, OUT_GRAMMAR_PATH)
        print(f"EBNF gerada e validada pelo XGrammar: {OUT_GRAMMAR_PATH}")
    else:
        grammar_path = BASE_DIR / ASSETS_DIR_NAME / GRAMMAR_DIR_NAME / "grammar.ebnf"
        if not grammar_path.exists():
            raise FileNotFoundError(
                f"Gramática não encontrada em {grammar_path} nem no DB"
            )
        terminal_list = terminals_for_run(DB_PATH)
        build_core_ebnf(terminal_list, CORE_GRAMMAR_PATH)
        xgr.Grammar.from_ebnf(grammar_path.read_text(encoding="utf-8"))
        print("DB não encontrado; usando a gramática de fallback validada pelo XGrammar")

    results = []
    terminals = set(terminal_list)
    ensure_ollama_available()
    for idx, prompt in enumerate(PROMPTS, start=1):
        print(f"\n=== Prompt {idx}/{len(PROMPTS)}: {prompt}")
        started_at = time.monotonic()
        try:
            generated = generate_with_ollama(prompt, terminals)
            elapsed = time.monotonic() - started_at
            status = "Válido" if generated.get("valid_swpc") else "Inválido"
            print(f"Estrutura ({elapsed:.1f}s): {generated['structure']} [{status}]")
            results.append({"prompt": prompt, **generated})
        except Exception as error:
            error_result = format_experiment_error(error)
            print(f"Erro: {error_result['error_type']}: {error_result['error']}")
            results.append({"prompt": prompt, **error_result})

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResultados salvos com sucesso em: {OUT_FILE}")


if __name__ == "__main__":
    main()
