# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 22


import json
from pathlib import Path
from collections import Counter

pasta = Path(
    "/kaggle/input/datasets/gabrielgasg/"
    "llama3-piloto04-swpc-swwc"
)

def carregar(nome):
    with (pasta / nome).open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

controle = carregar("01_treino_controle.jsonl")
experimental = carregar(
    "02_treino_experimental_swpc_swwc.jsonl"
)
teste = carregar("03_teste_estrutural_perguntas.jsonl")

assert len(controle) == 84
assert len(experimental) == 84
assert len(teste) == 30

# Conferir mesmas perguntas nos dois treinamentos
assert all(
    a["messages"][:-1] == b["messages"][:-1]
    for a, b in zip(controle, experimental)
)

# Conferir separação dos itens estruturais
itens_treino = {
    r["metadata"]["item"]
    for r in controle
    if r["metadata"].get("item")
}

itens_teste = {r["item"] for r in teste}

assert not (itens_treino & itens_teste), (
    "Há itens estruturais repetidos!"
)

print("=== PILOTO 04 VALIDADO ===")
print("Controle:", len(controle))
print("Experimental:", len(experimental))
print("Teste:", len(teste))

print("\nTreinamento:")
print(Counter(
    r["metadata"].get("tipo", "Linguístico")
    for r in controle
))

print("\nTeste:")
print(Counter(r["tipo"] for r in teste))

print("\n✅ Perguntas iguais nos dois grupos")
print("✅ Nenhum item estrutural repetido entre treino e teste")
print("✅ DADOS PRONTOS PARA EXPERIMENTAÇÃO")
