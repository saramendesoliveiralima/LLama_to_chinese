# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 8


import sys
import subprocess
import importlib.metadata as md
from pathlib import Path

pasta = Path("/usr/local/lib/python3.13/dist-packages/huggingface_hub")
arquivo = pasta / "errors.py"

print("Python:", sys.executable)
print("Hub instalado:", md.version("huggingface-hub"))
print("Arquivo existe:", arquivo.exists())

if arquivo.exists():
    texto = arquivo.read_text(encoding="utf-8")
    print("Classe XetAuthorizationError no arquivo:",
          "class XetAuthorizationError" in texto)
    print("Tamanho do arquivo:", len(texto))

print("\n=== TESTE EM PROCESSO LIMPO ===")

teste = subprocess.run(
    [
        sys.executable,
        "-c",
        "from huggingface_hub.errors import XetAuthorizationError; "
        "from transformers import AutoTokenizer; "
        "print('IMPORTAÇÃO OK')"
    ],
    capture_output=True,
    text=True
)

print("Código de saída:", teste.returncode)
print(teste.stdout)
if teste.returncode != 0:
    print(teste.stderr[-1500:])
