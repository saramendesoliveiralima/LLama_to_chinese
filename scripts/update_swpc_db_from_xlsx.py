#!/usr/bin/env python3
"""Script para atualizar o banco SQLite swpc_bnf_db.sqlite a partir das planilhas/CSVs brutos em assets/data/raw/."""

import csv
import json
import re
import sqlite3
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "assets" / "data" / "raw"
DB_PATH = REPO_ROOT / "assets" / "data" / "swpc_bnf_db.sqlite"


def parse_bnf_expression(expr: str):
    """Converte expressão BNF em string (ex: 'LR/<Gp,Mq>') para a estrutura dict/JSON do banco."""
    expr = expr.strip()
    if not expr:
        return None
    m = re.match(r"^([A-Za-z0-9_-]+)([/‡])?<(.+)>$", expr, re.DOTALL)
    if not m:
        return {"v": expr}

    op = m.group(1)
    delim = m.group(2) if m.group(2) else None
    inner = m.group(3).strip()

    args = []
    current = []
    depth = 0
    for char in inner:
        if char == "<":
            depth += 1
            current.append(char)
        elif char == ">":
            depth -= 1
            current.append(char)
        elif char == "," and depth == 0:
            args.append("".join(current).strip())
            current = []
        else:
            current.append(char)
    if current:
        args.append("".join(current).strip())

    args = [a for a in args if a]
    parsed_args = [parse_bnf_expression(a) for a in args]

    order_map = {
        "LR": ["l", "r"],
        "TB": ["t", "b"],
        "TMB": ["t", "m", "b"],
        "TBM": ["t", "b", "m"],
        "LMR": ["l", "m", "r"],
        "DL": ["d", "l"],
        "DT": ["d", "t"],
        "DB": ["d", "b"],
        "EF": ["e", "f"],
        "EL": ["e", "l"],
        "ET": ["e", "t"],
        "EB": ["e", "b"],
    }

    node = {"op": op, "delim": delim}
    keys = order_map.get(op)
    if keys and len(keys) == len(parsed_args):
        for k, a in zip(keys, parsed_args):
            node[k] = a
    else:
        node["args"] = parsed_args
    return node


def update_database(db_path: Path = DB_PATH, raw_dir: Path = RAW_DIR):
    hanzi_csv = raw_dir / "swpc_hanzi_v2.2.csv"
    if not hanzi_csv.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {hanzi_csv}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Mapeamentos de níveis e confiabilidade
    level_map = {
        "L1_Primitive": 1,
        "L2_or_Character": 2,
    }
    conf_map = {
        "high": 1,
        "low": 2,
        "medium": 3,
        "Desconhecido": 4,
    }

    # Mapa de códigos existentes em swpc_code
    code_cache = dict(cursor.execute("SELECT code_unit, code_id FROM swpc_code;").fetchall())

    # 1. Carregar todos os caracteres de swpc_hanzi_v2.2.csv
    # Respeitando precedência de baixo para cima (última definição sobrescreve anterior)
    hanzi_dict = {}
    with open(hanzi_csv, encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        for idx, row in enumerate(reader, start=2):
            if not row or len(row) < 11:
                continue
            ch = row[1].strip()
            if not ch or ch in ("Char", "汉字") or row[0] in ("图例说明",):
                continue
            if "Eular mandou" in row[0] or "versao" in row[0]:
                continue
            if row[0].isdigit() and int(row[0]) > 9000:
                continue

            s_row = row[0].strip() if row[0].strip().isdigit() else None
            hanzi_dict[ch] = {
                "source_row": int(s_row) if s_row else None,
                "code": row[2].strip(),
                "norm_seq": row[3].strip(),
                "length": int(row[4].strip()) if row[4].strip().isdigit() else None,
                "units": int(row[5].strip()) if row[5].strip().isdigit() else None,
                "level": row[6].strip(),
                "freq": float(row[7].strip()) if row[7].strip() and row[7].strip().replace(".", "", 1).replace("E-", "").replace("E+", "").isdigit() else None,
                "cat": int(row[8].strip()) if row[8].strip().isdigit() else None,
                "bnf": row[10].strip(),
                "conf": row[11].strip() if len(row) > 11 and row[11].strip() else "high",
                "is_dup_char": 1 if len(row) > 15 and row[15].strip() in ("1", "True", True) else 0,
                "is_dup_code": 1 if len(row) > 16 and row[16].strip() in ("1", "True", True) else 0,
            }

    print(f"Total de caracteres únicos consolidados do novo XLS: {len(hanzi_dict)}")

    # 2. Limpar tabelas de Hanzi para re-inserção consistente
    cursor.execute("DELETE FROM bnf_structures;")
    cursor.execute("DELETE FROM hanzi_swpc;")
    cursor.execute("DELETE FROM hanzi;")

    # 3. Inserir caracteres e estruturas BNF
    inserted_hanzi = 0
    inserted_structures = 0
    inserted_swpc_links = 0

    # Ordenar por source_row quando disponível, depois caracteres adicionais
    ordered_items = sorted(
        hanzi_dict.items(),
        key=lambda item: (item[1]["source_row"] is None, item[1]["source_row"] or 999999)
    )

    for hid, (ch, hinfo) in enumerate(ordered_items, start=1):
        level_id = level_map.get(hinfo["level"], 2)
        conf_id = conf_map.get(hinfo["conf"], 1)

        cursor.execute(
            """
            INSERT INTO hanzi (
                hanzi_id, character_char, code_length, num_units,
                frequency, category, is_duplicated_char, is_duplicated_code,
                level_id, confidence_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                hid,
                ch,
                hinfo["length"],
                hinfo["units"],
                hinfo["freq"],
                hinfo["cat"],
                hinfo["is_dup_char"],
                hinfo["is_dup_code"],
                level_id,
                conf_id,
            ),
        )
        inserted_hanzi += 1

        # Inserir estrutura BNF
        parsed_bnf = parse_bnf_expression(hinfo["bnf"])
        if parsed_bnf:
            cursor.execute(
                """
                INSERT INTO bnf_structures (hanzi_id, bnf_structure)
                VALUES (?, ?);
                """,
                (hid, json.dumps(parsed_bnf, ensure_ascii=False)),
            )
            inserted_structures += 1

        # Inserir componentes SWPC na ordem corrigida
        norm_tokens = [t.strip() for t in hinfo["norm_seq"].replace(",", " ").split() if t.strip()]
        for pos, token in enumerate(norm_tokens, start=1):
            cid = code_cache.get(token)
            if not cid:
                # Tenta normalização ou inserção de fallback
                cursor.execute(
                    "INSERT INTO swpc_code (code_unit, component_char, is_macro_unit) VALUES (?, ?, 0);",
                    (token, token),
                )
                cid = cursor.lastrowid
                code_cache[token] = cid

            cursor.execute(
                """
                INSERT OR REPLACE INTO hanzi_swpc (hanzi_id, code_id, position)
                VALUES (?, ?, ?);
                """,
                (hid, cid, pos),
            )
            inserted_swpc_links += 1

    # 4. Atualizar os vínculos de hanzi_id em swwc_word_components
    cursor.execute(
        """
        UPDATE swwc_word_components
        SET hanzi_id = (
            SELECT h.hanzi_id
            FROM hanzi h
            WHERE h.character_char = swwc_word_components.char_text
            LIMIT 1
        );
        """
    )

    conn.commit()
    conn.close()

    print(f"Sucesso! Banco atualizado:")
    print(f"  - Hanzi cadastrados: {inserted_hanzi}")
    print(f"  - Estruturas BNF cadastradas: {inserted_structures}")
    print(f"  - Vínculos hanzi_swpc gravados: {inserted_swpc_links}")


if __name__ == "__main__":
    update_database()
