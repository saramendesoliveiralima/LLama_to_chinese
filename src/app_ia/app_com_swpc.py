"""Geração SWPC usando o Ollama local e validação da gramática SWPC."""

import json
import re
import sqlite3
import traceback
from urllib.request import Request, urlopen
from pathlib import Path

# Configurações iniciais
MODEL_NAME = "llama3.1:8b"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
XGRAMMAR_REFERENCE = "https://arxiv.org/abs/2411.15100v3"
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "assets" / "data" / "swpc_bnf_db.sqlite"
OUT_GRAMMAR_PATH = BASE_DIR / "assets" / "grammar" / "swpc.bnf"
CORE_GRAMMAR_PATH = BASE_DIR / "assets" / "grammar" / "swpc_core.bnf"
OUT_DIR = BASE_DIR / "outputs"
OUT_FILE = OUT_DIR / "swpc_results.json"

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
    """Constrói uma gramática EBNF a partir do banco SQLite do SWPC."""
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

    def quote_tok(tok: str) -> str:
        return json.dumps(str(tok), ensure_ascii=False)

    def node_to_ebnf(node):
        if node is None:
            return ""
        if isinstance(node, str):
            return node if node in code_map else quote_tok(node)
        if isinstance(node, (int, float)):
            return quote_tok(node)
        if isinstance(node, list):
            parts = [node_to_ebnf(n) for n in node]
            return " | ".join(p for p in parts if p)
        if isinstance(node, dict):
            if "v" in node:
                v = node["v"]
                if isinstance(v, str) and v.startswith("$"):
                    return v[1:]
                return v if v in code_map else quote_tok(v)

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

    lines = []
    for code_unit, char in code_map.items():
        lines.append(f"{code_unit} ::= {quote_tok(char)}")

    for mu_name, unit_json in mu_map.items():
        if unit_json is None:
            continue
        try:
            expansion = node_to_ebnf(unit_json)
            if expansion:
                lines.append(f"{mu_name} ::= {expansion}")
        except Exception as e:
            lines.append(f"# Erro ao analisar macro_unit {mu_name}: {e}")

    hanzi_lhs_names = []
    for hanzi_id, bnf_json_text in bnf_rows:
        try:
            node = json.loads(bnf_json_text)
        except Exception:
            node = bnf_json_text
        expansion = node_to_ebnf(node)
        lhs = f"HANZI_{hanzi_id}"
        if char := hanzi_map.get(hanzi_id):
            lines.append(f"# {lhs} = {char}")
        if expansion:
            lines.append(f"{lhs} ::= {expansion}")
            hanzi_lhs_names.append(lhs)

    if hanzi_lhs_names:
        lines.append(f"root ::= {' | '.join(hanzi_lhs_names)}")

    ebnf_text = "\n".join(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(ebnf_text, encoding="utf-8")
    return ebnf_text


# Gerenciamento da Gramática (DB vs Fallback)
if DB_PATH.exists():
    print(f"Construindo EBNF a partir do DB: {DB_PATH}")
    terminals = load_terminals_from_db(DB_PATH)
    core_grammar = build_core_ebnf(terminals, CORE_GRAMMAR_PATH)
    print(
        f"Regras núcleo SWPC compiladas a partir de {len(terminals)} terminais: "
        f"{CORE_GRAMMAR_PATH}"
    )
    grammar = build_ebnf_from_db(DB_PATH, OUT_GRAMMAR_PATH)
    print(f"EBNF gerada salva em: {OUT_GRAMMAR_PATH}")
else:
    grammar_path = BASE_DIR / "assets" / "grammar" / "grammar.ebnf"
    if not grammar_path.exists():
        raise FileNotFoundError(f"Gramática não encontrada em {grammar_path} nem no DB")
    core_grammar = build_core_ebnf(
        ["木", "目", "雨", "日", "口", "水"], CORE_GRAMMAR_PATH
    )
    grammar = grammar_path.read_text(encoding="utf-8")
    OUT_GRAMMAR_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_GRAMMAR_PATH.write_text(grammar, encoding="utf-8")
    print(f"DB não encontrado; gramática de fallback copiada para: {OUT_GRAMMAR_PATH}")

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


def generate_with_ollama(prompt: str, terminals: set[str]) -> dict:
    """Gera uma estrutura via Ollama e valida o resultado contra SWPC."""
    schema = {
        "type": "object",
        "properties": {"structure": {"type": "string"}},
        "required": ["structure"],
        "additionalProperties": False,
    }
    payload = {
        "model": MODEL_NAME,
        "stream": False,
        "format": schema,
        "messages": [
            {
                "role": "system",
                "content": (
                    "Responda somente JSON. O campo structure deve conter "
                    "uma expressão SWPC usando apenas um destes terminais: "
                    f"{', '.join(sorted(terminals))}. Use LR, TB ou TMB."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "options": {"temperature": 0},
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=180) as response:
        result = json.loads(response.read().decode("utf-8"))
    message = json.loads(result["message"]["content"])
    structure = str(message["structure"]).strip()
    return {
        "structure": structure,
        "valid_swpc": validate_structure(structure, terminals),
    }

# Lista de Prompts
prompts = [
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


results = []
terminals = set(load_terminals_from_db(DB_PATH)) if DB_PATH.exists() else set()

for idx, prompt in enumerate(prompts, start=1):
    print(f"\n=== Prompt {idx}/{len(prompts)}: {prompt}")
    try:
        generated = generate_with_ollama(prompt, terminals)
        print(f"Estrutura: {generated['structure']}")
        results.append({"prompt": prompt, **generated})
    except Exception:
        results.append({"prompt": prompt, "error": traceback.format_exc()})

# Salvamento dos resultados
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\nResultados salvos com sucesso em: {OUT_FILE}")