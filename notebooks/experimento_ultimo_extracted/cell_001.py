# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 1


import torch
import json
from pathlib import Path

base = Path("/kaggle/input")

nomes = [
    "piloto02_rev1_pt_zh_treino.jsonl",
    "piloto03_prompts.jsonl"
]

for nome in nomes:
    caminhos = list(base.rglob(nome))
    
    if len(caminhos) != 1:
        print(f"ERRO: {nome} — encontrados {len(caminhos)} arquivos")
        continue

    with caminhos[0].open(encoding="utf-8") as f:
        dados = [json.loads(linha) for linha in f if linha.strip()]
    
    print(f"\nArquivo: {nome}")
    print(f"Registros: {len(dados)}")
    print(f"Campos: {list(dados[0].keys())}")
    print("Primeiro exemplo:")
    print(json.dumps(dados[0], ensure_ascii=False, indent=2))

else:
    print("Nenhuma GPU detectada.")
