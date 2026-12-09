# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 14


from pathlib import Path
from IPython.display import display, FileLink
import json

arquivo = Path(
    "/kaggle/working/piloto03_baseline_llama3.jsonl"
)

with arquivo.open(encoding="utf-8") as f:
    resultados = [
        json.loads(linha)
        for linha in f
        if linha.strip()
    ]

print("Resultados registrados:", len(resultados))
print("Tamanho do arquivo:", arquivo.stat().st_size, "bytes")

if len(resultados) == 30:
    print("✅ Baseline completo!")
else:
    print("⚠️ Verificar quantidade de respostas.")

display(FileLink(str(arquivo)))
