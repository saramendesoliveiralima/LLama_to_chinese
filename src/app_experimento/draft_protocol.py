"""Preparacao do protocolo XS-BNF v0.1 incorporado ao notebook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL_PATH = ROOT / "assets" / "data" / "XS_BNF_v01_76_DRAFT.jsonl"


def read_protocol(path: Path = PROTOCOL_PATH) -> list[dict[str, Any]]:
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Protocolo DRAFT nao encontrado: {path}")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != 76:
        raise ValueError(f"Protocolo DRAFT: esperados 76 itens, encontrados {len(rows)}.")
    swpc = sum(row["tipo"] == "SWPC" for row in rows)
    swwc = sum(row["tipo"] == "SWWC" for row in rows)
    if (swpc, swwc) != (34, 42):
        raise ValueError(f"Protocolo DRAFT: contagem inesperada SWPC/SWWC = {swpc}/{swwc}.")
    if len({row["id"] for row in rows}) != 76:
        raise ValueError("Protocolo DRAFT: IDs repetidos.")
    return rows


def build_draft_prompt(row: dict[str, Any], phrasing: str = "EN-A") -> dict[str, Any]:
    item = str(row["item"])
    task = str(row["task"])
    if task == "Parse":
        if row["tipo"] == "SWPC":
            prompt = f"Write the SWPC-BNF expression for {item}. Reply exactly as: {item} = expression."
        else:
            prompt = f"Analyze the Chinese word {item} using SWWC-BNF. Reply as word = formula."
    elif task == "Generate + name":
        prompt = f"Generate the Hanzi and complete expression described by: {row['group']}."
    elif task == "VALID/INVALID + fix":
        prompt = f"Judge this structural analysis for {item}. Reply VALID; - or INVALID; corrected-formula."
    elif task == "Decode":
        prompt = f"Decode this structural expression for {item}. Reply with the Chinese text only."
    elif task == "Fill template":
        prompt = f"Fill the structural template for {item} and give the complete assignment."
    elif task == "Infer word + parse":
        prompt = f"Infer the Chinese expression for the context of {item}, then provide the parse."
    else:
        prompt = f"Complete the {task} task for {item}."

    if phrasing == "ZH":
        prompt = f"请完成以下任务，只输出要求的答案，不要解释。\n{prompt}"
    elif phrasing == "PT":
        prompt = f"Complete a tarefa a seguir e responda somente no formato solicitado, sem explicacoes.\n{prompt}"
    return {
        "item_id": row["id"],
        "item": item,
        "tipo": row["tipo"],
        "tarefa": task,
        "phrasing": phrasing,
        "prompt": prompt,
        "gold_draft": row["gold_draft"],
    }
