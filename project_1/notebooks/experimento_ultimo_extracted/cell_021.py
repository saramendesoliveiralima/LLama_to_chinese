# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 21


import kagglehub
from pathlib import Path

# Dataset do Piloto 04
dataset = "gabrielgasg/llama3-piloto04-swpc-swwc"

print("Carregando dataset do Piloto 04...")

pasta = Path(kagglehub.dataset_download(dataset))

print("\nLocal:", pasta)
print("\n=== ARQUIVOS ENCONTRADOS ===")

for arquivo in sorted(pasta.rglob("*")):
    if arquivo.is_file():
        print(arquivo.name)

print("\n=== VERIFICAÇÃO ===")

esperados = [
    "01_treino_controle.jsonl",
    "02_treino_experimental_swpc_swwc.jsonl",
    "03_teste_estrutural_perguntas.jsonl"
]

for nome in esperados:
    encontrados = list(pasta.rglob(nome))
    print(
        "✅" if len(encontrados) == 1 else "❌",
        nome
    )
