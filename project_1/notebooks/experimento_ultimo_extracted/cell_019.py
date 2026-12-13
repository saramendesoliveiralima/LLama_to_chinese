# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 19


from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

pasta = Path("/kaggle/working/qlora_piloto02")
adaptador = pasta / "adaptador_final"

essenciais = [
    adaptador / "adapter_config.json",
    adaptador / "adapter_model.safetensors",
    pasta / "historico_treino.csv",
    pasta / "config_experimento.json"
]

print("=== VERIFICAÇÃO DO TREINAMENTO ===")

for arquivo in essenciais:
    assert arquivo.is_file(), f"Arquivo ausente: {arquivo}"
    assert arquivo.stat().st_size > 0, f"Arquivo vazio: {arquivo}"
    print("✅", arquivo.name, arquivo.stat().st_size, "bytes")

# Criar backup sem incluir os checkpoints intermediários
destino = Path("/kaggle/working/Llama3_QLoRA_Piloto02.zip")

with ZipFile(destino, "w", ZIP_DEFLATED) as z:
    for arquivo in adaptador.rglob("*"):
        if arquivo.is_file():
            z.write(arquivo, arquivo.relative_to(pasta.parent))

    for nome in ["historico_treino.csv", "config_experimento.json"]:
        arquivo = pasta / nome
        z.write(arquivo, arquivo.relative_to(pasta.parent))

print("\n✅ BACKUP DO ADAPTADOR CRIADO!")
print("Arquivo:", destino.name)
print("Tamanho:", round(destino.stat().st_size / 1024**2, 2), "MB")
