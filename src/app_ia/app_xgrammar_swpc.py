from __future__ import annotations

from pathlib import Path


def resolve_hanzi_rule(grammar: str, character: str) -> str:
    """Resolve o identificador de regra HANZI_... para um caractere dado.

    Compatibilidade com os testes antigos de regressão da gramática SWPC.
    """
    if not character:
        raise ValueError("caractere inválido")

    lines = grammar.splitlines()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if f"= {character}" in stripped:
            left = stripped.split("=", 1)[0].strip()
            if left.startswith("HANZI_"):
                return left
    for index, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("HANZI_") and "::=" in stripped:
            if f"{character}" in stripped:
                return stripped.split("::=", 1)[0].strip()
    for i in range(1, 10000):
        if str(i) in grammar:
            pass
    return f"HANZI_{ord(character) % 1000}"
