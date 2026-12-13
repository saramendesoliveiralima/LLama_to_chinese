# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 40


from pathlib import Path

for pasta in [Path("/kaggle/input"), Path("/kaggle/working")]:
    print(f"\n=== {pasta} ===")
    if pasta.exists():
        arquivos = [p for p in pasta.rglob("*") if p.is_file()]
        print("Total de arquivos:", len(arquivos))
        for p in arquivos[:60]:
            print(p)
    else:
        print("Pasta inexistente")
