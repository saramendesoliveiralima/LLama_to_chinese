# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 16


from IPython.display import display, FileLink
from pathlib import Path

arquivo = Path("/kaggle/working/piloto03_baseline_corrigido.jsonl")

print("Arquivo encontrado:", arquivo.exists())
display(FileLink(str(arquivo)))
