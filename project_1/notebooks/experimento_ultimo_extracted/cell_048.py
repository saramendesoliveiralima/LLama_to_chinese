# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 48


import os
import subprocess
from pathlib import Path

subprocess.run(
    ["pip", "-q", "install", "kagglehub"],
    check=True
)

import kagglehub

dataset = "gabrielgasg/xs-bnf-p09-p10-dados-auditados"

print("Tentando acessar o dataset existente...")
pasta = Path(kagglehub.dataset_download(dataset))

print("Dataset localizado em:", pasta)

for arquivo in pasta.rglob("*"):
    if arquivo.is_file():
        print("Arquivo:", arquivo)
