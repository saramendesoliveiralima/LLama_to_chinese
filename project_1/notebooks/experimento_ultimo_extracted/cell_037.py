# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 37


# RECUPERAR PREPARACAO CORRIGIDA DO P07
# Sem treinamento e sem GPU.

import os
import hashlib
import zipfile
from pathlib import Path

ESPERADO = (
    "2d9d03acd96f35b254ace552a67831865"
    "f301defe73f83d7cbdfffd262168641"
)

NOME = "prompts_sem_gabarito.jsonl"

DESTINO = Path(
    "/kaggle/working/XS_BNF_v01_preparacao_corrigida.zip"
)

encontrado = None

for raiz in ("/kaggle/input", "/kaggle/working"):

    for pasta, subpastas, arquivos in os.walk(raiz):

        profundidade = len(
            Path(pasta).relative_to(raiz).parts
        )

        if profundidade >= 6:
            subpastas[:] = []

        if NOME in arquivos:
            dados = (Path(pasta) / NOME).read_bytes()

            if hashlib.sha256(dados).hexdigest() == ESPERADO:
                encontrado = dados
                break

        for nome in arquivos:

            if not nome.lower().endswith(".zip"):
                continue

            try:
                with zipfile.ZipFile(Path(pasta) / nome) as z:
                    if NOME in z.namelist():
                        dados = z.read(NOME)

                        if hashlib.sha256(dados).hexdigest() == ESPERADO:
                            encontrado = dados
                            break
            except (OSError, zipfile.BadZipFile):
                pass

        if encontrado is not None:
            break

    if encontrado is not None:
        break

if encontrado is None:
    print(
        "PREPARACAO NAO ENCONTRADA. "
        "Adicione a versao corrigida (1) em Add Input."
    )
else:
    with zipfile.ZipFile(
        DESTINO, "w", zipfile.ZIP_DEFLATED
    ) as z:
        z.writestr(NOME, encontrado)

    print("PREPARACAO CORRIGIDA RECUPERADA!")
    print("Arquivo:", DESTINO)
    print("SHA-256: OK")
