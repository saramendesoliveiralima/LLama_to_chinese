# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 57

from pathlib import Path
import json

print("=== VERIFICAÇÃO DOS DATASETS SWPC / SWWC ===")

arquivos = []

for raiz in [Path("/kaggle/input"), Path("/kaggle/working")]:
    if raiz.exists():
        for p in raiz.rglob("*"):
            if p.is_file() and p.suffix.lower() in {".jsonl", ".xlsx", ".csv"}:
                nome = str(p).lower()
                if any(x in nome for x in ["swpc", "swwc", "piloto04", "v2.2"]):
                    arquivos.append(p)

arquivos = sorted(set(arquivos))

print(f"\nArquivos encontrados: {len(arquivos)}")

for i, arquivo in enumerate(arquivos, 1):
    print(f"\n{'='*60}")
    print(f"{i}. {arquivo}")

    if arquivo.suffix.lower() == ".jsonl":
        with arquivo.open("r", encoding="utf-8") as f:
            linhas = [json.loads(l) for l in f if l.strip()]

        print(f"Total de registros: {len(linhas)}")

        if linhas:
            print("Campos:", list(linhas[0].keys()))

            for j, exemplo in enumerate(linhas[:2], 1):
                print(f"\nEXEMPLO {j}:")
                print(json.dumps(
                    exemplo,
                    ensure_ascii=False,
                    indent=2
                )[:1800])

    else:
        print("Arquivo localizado. Conteúdo ainda não inspecionado.")

print("\n✅ VERIFICAÇÃO CONCLUÍDA")