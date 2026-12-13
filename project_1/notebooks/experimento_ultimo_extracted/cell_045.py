# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 45


# ============================================================
# RECUPERACAO DA AVALIACAO P09 + P10
# Corrige vocabulário do XGrammar e continua de onde parou.
# NAO TREINA. NAO RECARREGA O LLAMA.
# Execute em NOVA CELULA, no mesmo kernel.
# ============================================================

import json
import csv
import math
import os
import xgrammar as xgr

from pathlib import Path
from IPython.display import display, FileLink

necessarios = [
    "model", "tok", "DATA", "prompts", "golds",
    "OUT", "ZIP", "PRED", "CASES", "CONDITIONS",
    "COMPILED", "construir_gramatica", "inferir",
    "pontuar", "backup", "jsonlines", "ASSINATURA",
    "EOS", "info"
]

faltando = [x for x in necessarios if x not in globals()]

assert not faltando, (
    "O kernel perdeu as variaveis anteriores: "
    + str(faltando)
    + ". Nao execute esta recuperacao isoladamente."
)

assert PRED.exists(), (
    "Arquivo de respostas parciais nao encontrado."
)

# ------------------------------------------------------------
# 1. PRESERVAR AS RESPOSTAS JA GERADAS
# ------------------------------------------------------------

anteriores = jsonlines(PRED.read_bytes())

assert all(
    r["signature"] == ASSINATURA
    for r in anteriores
), "As respostas pertencem a outra configuracao."

feitos = {
    (r["item_id"], r["condition"])
    for r in anteriores
}

assert len(feitos) == len(anteriores), (
    "Existem respostas duplicadas no arquivo."
)

info("Respostas anteriores preservadas:", len(feitos))

backup()

# ------------------------------------------------------------
# 2. CORRIGIR O VOCABULARIO DO XGRAMMAR
# ------------------------------------------------------------

vocab_tokenizer = len(tok)

vocab_modelo = int(
    model.get_output_embeddings().weight.shape[0]
)

info("Tamanho do tokenizer:", vocab_tokenizer)
info("Tamanho da saida do Llama:", vocab_modelo)

assert vocab_modelo >= vocab_tokenizer
assert vocab_modelo > 128001

# O erro anterior veio de utilizar tok.vocab_size,
# que excluia os tokens especiais do Llama 3.
#
# Agora usamos o tamanho real da saida do modelo.

token_info = xgr.TokenizerInfo.from_huggingface(
    tok,
    vocab_size=vocab_modelo,
    stop_token_ids=EOS
)

compiler_corrigido = xgr.GrammarCompiler(token_info)

for dominio in DATA:

    tarefas = sorted({
        p["tarefa"]
        for p in prompts
        if p["tipo"] == dominio
    })

    for tarefa in tarefas:

        gramatica = construir_gramatica(
            dominio, tarefa
        )

        COMPILED[(dominio, tarefa)] = (
            compiler_corrigido.compile_grammar(
                gramatica
            )
        )

info("Gramaticas recompiladas com vocabulario completo.")

# ------------------------------------------------------------
# 3. CONFERIR OS GABARITOS DRAFT
# ------------------------------------------------------------

falhas = []

for g in golds:

    chave = (g["tipo"], g["tarefa"])

    matcher = xgr.GrammarMatcher(
        COMPILED[chave]
    )

    esperado = resposta_esperada(g)

    if not (
        matcher.accept_string(esperado)
        and matcher.is_completed()
    ):
        falhas.append(g["id"])

assert not falhas, (
    "Gramaticas nao aceitam os gabaritos: "
    + str(falhas)
)

info("Conferencia das gramaticas: OK.")

# ------------------------------------------------------------
# 4. CONTINUAR APENAS AS RESPOSTAS PENDENTES
# ------------------------------------------------------------

pendentes = [
    (p, cond)
    for p, cond in CASES
    if (p["item_id"], cond) not in feitos
]

info("Total programado:", len(CASES))
info("Ja concluidas:", len(feitos))
info("Pendentes:", len(pendentes))

executadas = 0

try:

    for p, cond in pendentes:

        chave = (p["item_id"], cond)

        if chave in feitos:
            continue

        # Reutiliza a funcao de inferencia original,
        # agora com as gramaticas corrigidas.
        registro = inferir(p, cond)

        with PRED.open(
            "a", encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(
                    registro,
                    ensure_ascii=False
                ) + "\n"
            )
            f.flush()

        feitos.add(chave)
        executadas += 1

        # Backup a cada quatro respostas adicionais.
        if executadas % 4 == 0:

            backup()

            info(
                "Respostas acumuladas:",
                len(feitos),
                "/",
                len(CASES)
            )

except BaseException:

    backup()

    info(
        "Interrupcao: respostas preservadas:",
        len(feitos)
    )

    info("ZIP parcial:", ZIP)

    raise

# ------------------------------------------------------------
# 5. CALCULAR METRICAS FINAIS
# ------------------------------------------------------------

resultados = jsonlines(PRED.read_bytes())

assert len(resultados) == len(CASES), (
    f"Avaliacao incompleta: "
    f"{len(resultados)}/{len(CASES)}."
)

def wilson(k, n):

    if not n:
        return None

    z = 1.96
    p = k / n
    d = 1 + z * z / n

    centro = (p + z*z/(2*n)) / d

    margem = (
        z * math.sqrt(
            p*(1-p)/n + z*z/(4*n*n)
        ) / d
    )

    return [
        round(centro - margem, 4),
        round(centro + margem, 4)
    ]


def estatisticas(registros):

    saida = {"n": len(registros)}

    for metrica in (
        "exact", "S", "C", "J", "F", "D"
    ):

        valores = [
            r[metrica]
            for r in registros
            if r[metrica] is not None
        ]

        if not valores:
            continue

        k = sum(valores)
        n = len(valores)

        saida[metrica] = {
            "k": k,
            "n": n,
            "rate": round(k/n, 4),
            "wilson95": wilson(k, n)
        }

    return saida


resumo = {}

for dominio in DATA:

    resumo[dominio] = {}

    for cond in CONDITIONS:

        dados = [
            r for r in resultados
            if r["domain"] == dominio
            and r["condition"] == cond
        ]

        resumo[dominio][cond] = {
            "overall": estatisticas(dados),

            "by_set": {
                s: estatisticas([
                    r for r in dados
                    if r["set"] == s
                ])
                for s in sorted({
                    r["set"] for r in dados
                })
            },

            "by_task": {
                t: estatisticas([
                    r for r in dados
                    if r["task"] == t
                ])
                for t in sorted({
                    r["task"] for r in dados
                })
            },

            "by_group": {
                g: estatisticas([
                    r for r in dados
                    if r["group"] == g
                ])
                for g in sorted({
                    r["group"] for r in dados
                })
            }
        }


(OUT / "scores.json").write_text(
    json.dumps(
        resumo,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

with (OUT / "comparacao.csv").open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    w = csv.writer(f)

    colunas = [
        "item_id", "domain", "condition",
        "task", "group", "gold_DRAFT",
        "extracted", "exact", "S", "C",
        "J", "F", "D",
        "prompt_13token_overlap"
    ]

    w.writerow(colunas)

    for r in resultados:
        w.writerow([
            r.get(c) for c in colunas
        ])

# Registro da correcao operacional
(OUT / "correcao_xgrammar.md").write_text(
    "# Correcao XGrammar\n\n"
    "A execucao inicial usou tok.vocab_size, "
    "que nao abrangia os tokens especiais "
    "do Llama 3.\n\n"
    f"Tokenizer: {vocab_tokenizer}\n\n"
    f"Saida do modelo: {vocab_modelo}\n\n"
    "A compilacao foi refeita usando o "
    "tamanho efetivo da saida do modelo. "
    "As respostas anteriores foram preservadas. "
    "Os testes permanecem na versao DRAFT.\n",
    encoding="utf-8"
)

backup()

# ------------------------------------------------------------
# 6. RESULTADOS
# ------------------------------------------------------------

info("AVALIACAO CONCLUIDA:", len(resultados), "respostas")

for dominio in resumo:

    for cond, dados in resumo[dominio].items():

        metricas = dados["overall"]

        info(
            dominio,
            cond,
            "Exact:",
            metricas.get("exact", {}).get("rate"),
            "Formato:",
            metricas.get("F", {}).get("rate")
        )

info("ZIP FINAL:", ZIP)

display(FileLink(str(ZIP)))
