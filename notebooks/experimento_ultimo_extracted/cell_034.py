# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 34


# ============================================================
# XS-BNF v0.1 — CORRECAO DA PREPARACAO
# 14 ENUNCIADOS EN-A EM INGLES
# Nao treina nem avalia modelos.
# ============================================================

import json
import hashlib
import os
import zipfile
from pathlib import Path
from collections import Counter

PASTA = Path(
    "/kaggle/working/XS_BNF_v01_preparacao"
)

ZIP = Path(
    "/kaggle/working/XS_BNF_v01_preparacao.zip"
)

NOMES = (
    "itens_76_gold_DRAFT.jsonl",
    "casos_gold_DRAFT.jsonl",
    "prompts_sem_gabarito.jsonl",
    "resumo.json",
    "LEIA_PRIMEIRO.txt",
)

# 1. Recuperar os arquivos da preparacao anterior

if ZIP.is_file():

    with zipfile.ZipFile(ZIP) as z:
        arquivos = {
            nome: z.read(nome)
            for nome in NOMES
        }

elif all((PASTA / nome).is_file() for nome in NOMES):

    arquivos = {
        nome: (PASTA / nome).read_bytes()
        for nome in NOMES
    }

else:

    encontrados = list(
        Path("/kaggle/input").rglob(
            "XS_BNF_v01_preparacao.zip"
        )
    )

    assert encontrados, (
        "Preparacao nao encontrada. Execute a celula "
        "anterior ou adicione o ZIP em Add Input."
    )

    with zipfile.ZipFile(encontrados[0]) as z:
        arquivos = {
            nome: z.read(nome)
            for nome in NOMES
        }

def ler_jsonl(conteudo):

    return [
        json.loads(linha)
        for linha in conteudo.decode("utf-8").splitlines()
        if linha.strip()
    ]

def escrever_jsonl(registros):

    texto = "".join(
        json.dumps(x, ensure_ascii=False) + "\n"
        for x in registros
    )

    return texto.encode("utf-8")

itens = ler_jsonl(
    arquivos["itens_76_gold_DRAFT.jsonl"]
)

casos = ler_jsonl(
    arquivos["casos_gold_DRAFT.jsonl"]
)

prompts = ler_jsonl(
    arquivos["prompts_sem_gabarito.jsonl"]
)

resumo = json.loads(
    arquivos["resumo.json"].decode("utf-8")
)

# 2. Verificar a integridade da preparacao

assert len(itens) == 76
assert len(casos) == 262
assert len(prompts) == 262

assert len({
    x["id"] for x in itens
}) == 76

assert len({
    x["item_id"] for x in casos
}) == 262

assert {
    x["item_id"] for x in casos
} == {
    x["item_id"] for x in prompts
}

assert sum(
    x["tipo"] == "SWPC"
    for x in itens
) == 34

assert sum(
    x["tipo"] == "SWWC"
    for x in itens
) == 42

# 3. Corrigir os 14 enunciados EN-A
# Nenhuma resposta esperada e alterada.

correcoes = 0

for caso in casos:

    if caso["phrasing"] != "EN-A":
        continue

    codigo = caso["source_id"]
    numero = int(codigo[1:])
    alvo = caso["item"]
    novo = None

    # SWPC — composicao sintetica e abstencao

    if codigo.startswith("A") and 23 <= numero <= 29:

        novo = (
            "Given this component composition: "
            + alvo
            + ". Identify the corresponding Chinese "
            "character, or ? if none is established. "
            "Reply in the format: "
            "character = SWPC-BNF expression."
        )

    # SWWC — completar modelos sem copiar exemplos

    elif codigo.startswith("B") and 36 <= numero <= 37:

        novo = (
            "Complete the SWWC-BNF template using "
            "the given substitutions. "
            "Do not copy the worked example. "
            "Reply in the format: "
            "word = SWWC-BNF expression. "
            + alvo
        )

    # SWWC — inferencia contextual

    elif codigo.startswith("B") and 38 <= numero <= 42:

        novo = (
            "Use the clue and the Chinese sentence "
            "to complete the blank. "
            "Provide the word and its SWWC-BNF parse. "
            "Reply in the format: "
            "word = SWWC-BNF expression. "
            + alvo
        )

    if novo is not None:

        if caso["prompt"] != novo:
            caso["prompt"] = novo
            correcoes += 1

assert correcoes in (0, 14), (
    f"Correcao parcial inesperada: {correcoes}."
)

# 4. Sincronizar os prompts SEM gabarito

por_id = {
    x["item_id"]: x
    for x in casos
}

for p in prompts:

    c = por_id[p["item_id"]]

    p["prompt"] = c["prompt"]

    assert "gold_draft" not in p
    assert "gold_rascunho" not in p
    assert "check" not in p

    assert all(
        p.get(k) == valor
        for k, valor in c.items()
        if k not in ("gold_draft", "check")
    )

# 5. Confirmar a distribuicao original

contagens = Counter(
    x["set"]
    for x in casos
)

assert contagens == {
    "T2_candidato": 62,
    "T3_candidato": 186,
    "T4": 7,
    "T5_parcial": 5,
    "PENDENTE_B6_B7": 2,
}

# 6. Atualizar registros de reproducibilidade

arquivos["casos_gold_DRAFT.jsonl"] = (
    escrever_jsonl(casos)
)

arquivos["prompts_sem_gabarito.jsonl"] = (
    escrever_jsonl(prompts)
)

resumo["prompts_ENA_corrigidos_para_ingles"] = 14

resumo["sha256_casos"] = hashlib.sha256(
    arquivos["casos_gold_DRAFT.jsonl"]
).hexdigest()

resumo["sha256_prompts_sem_gabarito"] = (
    hashlib.sha256(
        arquivos["prompts_sem_gabarito.jsonl"]
    ).hexdigest()
)

resumo["observacao_auditoria"] = (
    "Zero coincidencias exatas no teste preliminar "
    "NAO demonstra ausencia de vazamento. "
    "Faltam auditorias por prompt, familia estrutural "
    "e corpus completo."
)

resumo["status"] = (
    "RASCUNHO; gabaritos e particionamento "
    "nao congelados"
)

arquivos["resumo.json"] = json.dumps(
    resumo,
    ensure_ascii=False,
    indent=2
).encode("utf-8")

arquivos["LEIA_PRIMEIRO.txt"] = (
    "XS-BNF v0.1: 76 itens; 262 prompts; "
    "14 enunciados EN-A corrigidos para ingles.\n"
    "Os gabaritos sao provisórios. "
    "Os prompts nao incluem gabaritos.\n"
    "T2/T3 sao candidatos; T5 e parcial; "
    "B36/B37 continuam pendentes.\n"
    "Zero coincidencias exatas nao garante "
    "ausencia de vazamento.\n"
    "NAO calcular nem publicar metricas oficiais "
    "com estes dados.\n"
).encode("utf-8")

# 7. Validacao final antes de salvar

assert len(
    ler_jsonl(
        arquivos["casos_gold_DRAFT.jsonl"]
    )
) == 262

assert len(
    ler_jsonl(
        arquivos["prompts_sem_gabarito.jsonl"]
    )
) == 262

assert len(
    ler_jsonl(
        arquivos["itens_76_gold_DRAFT.jsonl"]
    )
) == 76

# 8. Atualizar o MESMO ZIP, sem criar outras versoes

PASTA.mkdir(
    parents=True,
    exist_ok=True
)

temporario = ZIP.with_suffix(".zip.tmp")

with zipfile.ZipFile(
    temporario,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    for nome in NOMES:
        z.writestr(nome, arquivos[nome])

with zipfile.ZipFile(temporario) as z:

    assert z.testzip() is None
    assert set(z.namelist()) == set(NOMES)

os.replace(
    temporario,
    ZIP
)

for nome in NOMES:

    (PASTA / nome).write_bytes(
        arquivos[nome]
    )

# 9. Resultado

print("\nXS-BNF v0.1 — PREPARACAO CORRIGIDA")

print("Itens: 76 (34 SWPC, 42 SWWC)")
print("Prompts: 262")

print(
    "Enunciados EN-A corrigidos nesta execucao:",
    correcoes
)

print(
    "Total de enunciados EN-A ajustados no ZIP: 14"
)

print(
    "Gabaritos preservados; "
    "auditoria de vazamento pendente."
)

print("ZIP atualizado:", ZIP)
