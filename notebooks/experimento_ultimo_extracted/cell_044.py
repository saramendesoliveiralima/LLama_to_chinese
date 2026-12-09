# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 44


# ============================================================
# XS-BNF — AVALIACAO P09 SWWC + P10 SWPC
# LLAMA ORIGINAL / QLORA, COM E SEM XGRAMMAR
#
# UMA CELULA KAGGLE. NAO FAZ TREINAMENTO.
#
# Add Input:
#   - XS_BNF_P09_SWWC.zip
#   - XS_BNF_P10_SWPC.zip
#   - XS_BNF_P09_P10_dados_auditados
#   - xs-bnf-v01-preparacao-1
#
# GPU: Tesla T4
# Secret: HF_TOKEN
#
# Testes: protocolo v0.1 DRAFT, ainda nao congelado.
# ============================================================

import os
import sys
import re
import gc
import csv
import json
import time
import math
import zipfile
import hashlib
import shutil
import subprocess
import importlib.util
import unicodedata

from pathlib import Path
from collections import Counter
from datetime import datetime, timezone

# ------------------------------------------------------------
# 1. CONFIGURACAO
# ------------------------------------------------------------

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

OUT = Path("/kaggle/working/XS_BNF_AVALIACAO_P09_P10")
ZIP = Path("/kaggle/working/XS_BNF_AVALIACAO_P09_P10.zip")

OUT.mkdir(parents=True, exist_ok=True)

SEED = 20261204
MAX_NEW_TOKENS = 512
BACKUP_CADA = 8

# False = primeira rodada, 76 itens-base.
# True = rodada ampliada, com 262 perguntas.
AVALIACAO_COMPLETA = False

PESOS = {
    "P09": {
        "domain": "SWWC",
        "sha": "03b8c1f66bf197b839152463228ff9f4a00d5b58ec8b9d4aaa40507508b793ce",
    },
    "P10": {
        "domain": "SWPC",
        "sha": "10fbec7ea8b776b31eea53c06d7ea1ea94bfafe775d6de6e6ff93fc3dd625f58",
    },
}

TEST_SHA = (
    "2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641"
)

GOLD_SHA = (
    "a2134b1408c1d45242cee3e41e7b0c013d3b3e64ff0500dbb162b6430bec31f3"
)


def info(*args):
    print("[AVALIACAO XS-BNF]", *args, flush=True)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloco in iter(lambda: f.read(2**20), b""):
            h.update(bloco)
    return h.hexdigest()


def jsonlines(data):
    return [
        json.loads(linha)
        for linha in data.decode("utf-8").splitlines()
        if linha.strip()
    ]


def backup():
    temp = Path(str(ZIP) + ".tmp")

    with zipfile.ZipFile(
        temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1
    ) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file() and "_adaptadores" not in p.parts:
                z.write(p, p.relative_to(OUT.parent))

    os.replace(temp, ZIP)


# ------------------------------------------------------------
# 2. ENCONTRAR ARQUIVOS DO PROTOCOLO
# ------------------------------------------------------------

def encontrar_arquivo(nome, hash_esperado):
    raiz = Path("/kaggle/input")

    for p in raiz.rglob(nome):
        if p.is_file() and sha_file(p) == hash_esperado:
            return p.read_bytes()

    for p in raiz.rglob("*.zip"):
        try:
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n == nome or n.endswith("/" + nome):
                        data = z.read(n)
                        if sha_bytes(data) == hash_esperado:
                            return data
        except (OSError, zipfile.BadZipFile):
            pass

    raise FileNotFoundError(
        f"Arquivo {nome} nao encontrado. "
        "Vincule xs-bnf-v01-preparacao-1 em Add Input."
    )


def encontrar_gold(dominio, divisao):
    nome = f"{dominio}/{divisao}_gold.jsonl"

    for p in Path("/kaggle/input").rglob(
        f"{divisao}_gold.jsonl"
    ):
        if p.parent.name == dominio:
            return jsonlines(p.read_bytes())

    for p in Path("/kaggle/input").rglob("*.zip"):
        try:
            with zipfile.ZipFile(p) as z:
                if nome in z.namelist():
                    return jsonlines(z.read(nome))
        except (OSError, zipfile.BadZipFile):
            pass

    raise FileNotFoundError(
        f"Falta {nome}. Vincule o dataset P09/P10 auditado."
    )


def localizar_adaptador(nome):
    esperado = PESOS[nome]["sha"]
    destino = OUT / "_adaptadores" / nome
    destino.mkdir(parents=True, exist_ok=True)

    pesos = destino / "adapter_model.safetensors"

    if pesos.exists() and sha_file(pesos) == esperado:
        return destino

    # Dataset extraido pelo Kaggle
    for p in Path("/kaggle/input").rglob(
        "adapter_model.safetensors"
    ):
        if p.stat().st_size != 167832240:
            continue

        if sha_file(p) == esperado:
            cfg = p.parent / "adapter_config.json"
            assert cfg.is_file()

            shutil.copy2(p, pesos)
            shutil.copy2(
                cfg, destino / "adapter_config.json"
            )

            info(nome, "encontrado:", p)
            return destino

    # Arquivo ZIP ainda compactado
    for p in Path("/kaggle/input").rglob("*.zip"):
        if (
            nome.lower() not in p.name.lower()
            and PESOS[nome]["domain"].lower()
            not in p.name.lower()
        ):
            continue

        try:
            with zipfile.ZipFile(p) as z:
                candidatos = [
                    x for x in z.namelist()
                    if x.endswith("/adapter_model.safetensors")
                ]

                for membro in candidatos:
                    if z.getinfo(membro).file_size != 167832240:
                        continue

                    with z.open(membro) as origem:
                        with pesos.open("wb") as saida:
                            shutil.copyfileobj(origem, saida)

                    if sha_file(pesos) != esperado:
                        continue

                    cfg = (
                        membro.rsplit("/", 1)[0]
                        + "/adapter_config.json"
                    )

                    (destino / "adapter_config.json").write_bytes(
                        z.read(cfg)
                    )

                    info(nome, "extraido:", p)
                    return destino

        except (OSError, KeyError, zipfile.BadZipFile):
            pass

    raise FileNotFoundError(
        f"Adaptador {nome} nao encontrado. "
        f"Adicione XS_BNF_{nome}_{PESOS[nome]['domain']}.zip "
        "ao Kaggle em Add Input."
    )


info("Conferindo protocolo, dados e adaptadores...")

prompts = jsonlines(
    encontrar_arquivo("prompts_sem_gabarito.jsonl", TEST_SHA)
)
golds = jsonlines(
    encontrar_arquivo("itens_76_gold_DRAFT.jsonl", GOLD_SHA)
)

assert len(prompts) == 262
assert len(golds) == 76

G = {g["id"]: g for g in golds}


def resposta_esperada(g):
    if g["tarefa"] == "Parse":
        return g["item"] + " = " + g["gold_rascunho"]
    return g["gold_rascunho"]


DATA = {
    dominio: {
        "train": encontrar_gold(dominio, "train"),
        "val": encontrar_gold(dominio, "val"),
    }
    for dominio in ("SWPC", "SWWC")
}

assert all(
    len(DATA[d]["train"]) == 1000
    and len(DATA[d]["val"]) == 100
    for d in DATA
)

ADAPTER = {
    "P09": localizar_adaptador("P09"),
    "P10": localizar_adaptador("P10"),
}

info("Dados conferidos: P09, P10 e 76 itens DRAFT.")


# ------------------------------------------------------------
# 3. INSTALAR DEPENDENCIAS
# ------------------------------------------------------------

for modulo, pacote in [
    ("bitsandbytes", "bitsandbytes"),
    ("peft", "peft"),
    ("accelerate", "accelerate"),
    ("xgrammar", "xgrammar==0.2.9"),
]:
    if importlib.util.find_spec(modulo) is None:
        info("Instalando:", pacote)
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q", pacote
        ])

import torch
import transformers
import xgrammar as xgr

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    set_seed,
)
from peft import PeftModel
from xgrammar.contrib.hf import LogitsProcessor
from IPython.display import display, FileLink

assert torch.cuda.is_available(), "Ative GPU Tesla T4."

livre, total = torch.cuda.mem_get_info(0)

info(
    "GPU:", torch.cuda.get_device_name(0),
    "| Memoria livre:", round(livre / 2**30, 2), "GiB"
)

assert livre > 8 * 2**30, (
    "Memoria GPU insuficiente. Reinicie a sessao limpa."
)

TOKEN = (
    os.environ.get("HF_TOKEN")
    or os.environ.get("HUGGING_FACE_HUB_TOKEN")
)

if not TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass

assert TOKEN, "Configure HF_TOKEN no Kaggle Secrets."

set_seed(SEED)


# ------------------------------------------------------------
# 4. CARREGAR LLAMA E ADAPTADORES, SEM TREINAR
# ------------------------------------------------------------

tok = AutoTokenizer.from_pretrained(
    BASE, token=TOKEN, use_fast=True
)

tok.pad_token = tok.pad_token or tok.eos_token

gc.collect()
torch.cuda.empty_cache()

info("Carregando modelo-base original em 4 bits...")

model = AutoModelForCausalLM.from_pretrained(
    BASE,
    token=TOKEN,
    device_map={"": 0},
    dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    ),
    attn_implementation="eager",
    low_cpu_mem_usage=True,
)

model = PeftModel.from_pretrained(
    model,
    str(ADAPTER["P09"]),
    adapter_name="P09",
    is_trainable=False,
)

model.load_adapter(
    str(ADAPTER["P10"]),
    adapter_name="P10",
    is_trainable=False,
)

model.eval()

info("Llama original, P09 e P10 carregados.")


# ------------------------------------------------------------
# 5. GRAMATICA GENERICA PARA XGRAMMAR
# ------------------------------------------------------------

HAN = (
    r"[\u3400-\u9fff\U00020000-\U0002a6df"
    r"\u2e80-\u2eff\uf900-\ufaff]"
)

OPS = {}

for dominio in DATA:
    encontrados = set()

    for divisao in ("train", "val"):
        for x in DATA[dominio][divisao]:
            encontrados.update(
                re.findall(
                    r"([A-Za-z][A-Za-z0-9\-]*[\/‡]?)<",
                    x["expr"],
                )
            )

    for g in golds:
        if g["tipo"] == dominio:
            encontrados.update(
                re.findall(
                    r"([A-Za-z][A-Za-z0-9\-]*[\/‡]?)<",
                    g["gold_rascunho"],
                )
            )

    OPS[dominio] = sorted(
        encontrados, key=lambda x: (-len(x), x)
    )


def construir_gramatica(dominio, tarefa):
    operadores = " | ".join(
        json.dumps(op, ensure_ascii=False)
        for op in OPS[dominio]
    )

    regras = (
        f"han ::= {HAN}\n"
        "name ::= han{1,8}\n"
        "leaf ::= han{1,8} | [A-Za-z] [A-Za-z]\n"
        f"op ::= {operadores}\n"
        'expr ::= "LEX" | op "<" arg ("," arg){0,2} ">"\n'
        "arg ::= leaf | expr"
    )

    if tarefa == "Expression → word":
        raiz = "root ::= name"

    elif tarefa == "VALID/INVALID + fix":
        raiz = (
            'root ::= "VALID; -" | "INVALID; " expr'
        )

    elif tarefa == "Parse both + YES/NO":
        raiz = (
            'root ::= expr "; " expr "; " ("YES" | "NO")'
        )

    else:
        nome = (
            '(han | "?")'
            if dominio == "SWPC"
            else "name"
        )
        raiz = f'root ::= {nome} " = " expr'

    return raiz + "\n" + regras


compiler = xgr.GrammarCompiler(
    xgr.TokenizerInfo.from_huggingface(
        tok, vocab_size=tok.vocab_size
    )
)

COMPILED = {}

for dominio in DATA:
    tarefas = {
        p["tarefa"]
        for p in prompts
        if p["tipo"] == dominio
    }

    for tarefa in sorted(tarefas):
        grammar = construir_gramatica(dominio, tarefa)

        COMPILED[(dominio, tarefa)] = (
            compiler.compile_grammar(grammar)
        )

        nome = re.sub(r"[^A-Za-z]", "_", tarefa)

        (OUT / f"{dominio}_{nome}.ebnf").write_text(
            grammar, encoding="utf-8"
        )

# Verificar que os formatos dos gabaritos sao admitidos.
# Os gabaritos NAO serao passados ao modelo na inferencia.

falhas = []

for g in golds:
    try:
        matcher = xgr.GrammarMatcher(
            COMPILED[(g["tipo"], g["tarefa"])]
        )

        ok = (
            matcher.accept_string(resposta_esperada(g))
            and matcher.is_completed()
        )

        if not ok:
            falhas.append(g["id"])

    except Exception as e:
        falhas.append(f"{g['id']}: {e}")

assert not falhas, (
    "A gramatica nao cobre estes gabaritos: "
    + str(falhas)
)

info("XGrammar compilado e conferido.")


# ------------------------------------------------------------
# 6. NORMALIZACAO E CORRECAO
# ------------------------------------------------------------

FULLW = {
    ord(chr(v)): chr(v - 0xFEE0)
    for v in range(0xFF01, 0xFF5F)
}
FULLW[0x3000] = " "


def norm(s):
    s = unicodedata.normalize("NFC", str(s))
    s = s.translate(FULLW)
    s = re.sub(r"\s+", "", s)
    return s.replace("(", "<").replace(")", ">")


def expr_valida(value):
    s = norm(value)

    if s == "LEX":
        return True

    def analisar(t, depth=0):
        if depth > 12:
            return False

        if re.fullmatch(
            r"[\u3400-\u9fff\U00020000-\U0002a6df"
            r"\u2e80-\u2eff\uf900-\ufaff]{1,8}"
            r"|[A-Za-z]{2}",
            t,
        ):
            return True

        m = re.match(
            r"^([A-Za-z][A-Za-z0-9\-]*[\/‡]?)<",
            t,
        )

        if not m or not t.endswith(">"):
            return False

        if not any(
            m.group(1) in valores
            for valores in OPS.values()
        ):
            return False

        interior = t[m.end():-1]
        partes = []
        inicio = 0
        nivel = 0

        for i, c in enumerate(interior):
            if c == "<":
                nivel += 1
            elif c == ">":
                nivel -= 1
            elif c == "," and nivel == 0:
                partes.append(interior[inicio:i])
                inicio = i + 1

            if nivel < 0:
                return False

        partes.append(interior[inicio:])

        return (
            nivel == 0
            and 1 <= len(partes) <= 3
            and all(analisar(p, depth + 1) for p in partes)
        )

    return analisar(s)


def extrair(raw, tarefa):
    texto = raw.split("</think>")[-1]

    for line in texto.splitlines():
        v = line.strip()

        if not v:
            continue

        if tarefa == "VALID/INVALID + fix":
            if re.match(r"^(VALID|INVALID)\s*;", v, re.I):
                return v

        elif tarefa == "Parse both + YES/NO":
            if v.count(";") >= 2:
                return v

        elif tarefa == "Expression → word":
            if re.fullmatch(
                r"[\u3400-\u9fff\U00020000-\U0002a6df]{1,12}",
                v,
            ):
                return v

        elif re.match(r"^\S+\s*=\s*\S+", v):
            return v

    return ""


def formato_valido(resposta, tarefa):
    if not resposta:
        return False

    s = norm(resposta)

    if tarefa == "VALID/INVALID + fix":
        return (
            s == "VALID;-"
            or (
                s.startswith("INVALID;")
                and expr_valida(s.partition(";")[2])
            )
        )

    if tarefa == "Parse both + YES/NO":
        p = s.split(";")
        return (
            len(p) == 3
            and all(expr_valida(x) for x in p[:2])
            and p[2] in ("YES", "NO")
        )

    if tarefa == "Expression → word":
        return bool(re.fullmatch(
            r"[\u3400-\u9fff\U00020000-\U0002a6df]{1,12}",
            s,
        ))

    if "=" not in s:
        return False

    nome, expr = s.split("=", 1)

    return (
        bool(re.fullmatch(
            r"[\u3400-\u9fff\U00020000-\U0002a6df]{1,8}|\?",
            nome,
        ))
        and expr_valida(expr)
    )


def pontuar(r):
    g = G[r["source_id"]]
    tarefa = r["task"]

    pred = norm(r["extracted"])
    gold = norm(resposta_esperada(g))

    S = None
    C = None
    J = None

    if tarefa == "VALID/INVALID + fix":
        pp = pred.split(";")
        gg = gold.split(";")

        J = int(
            len(pp) == 2
            and pp[0] == gg[0]
        )

        S = int(
            len(pp) == 2
            and pp[1] == gg[1]
        )

    elif tarefa == "Parse both + YES/NO":
        pp = pred.split(";")
        gg = gold.split(";")

        J = int(
            len(pp) == 3
            and pp[-1] == gg[-1]
        )

        S = int(
            len(pp) == 3
            and pp[:2] == gg[:2]
        )

    elif tarefa != "Expression → word":
        pp = pred.split("=", 1)
        gg = gold.split("=", 1)

        S = int(
            len(pp) == 2
            and len(gg) == 2
            and pp[1] == gg[1]
        )

        if r["domain"] == "SWPC":
            C = int(
                len(pp) == 2
                and len(gg) == 2
                and pp[0] == gg[0]
            )

    F = int(formato_valido(r["extracted"], tarefa))

    D = int(r["hit_limit"])

    return {
        "exact": int(bool(pred) and pred == gold),
        "S": S,
        "C": C,
        "J": J,
        "F": F,
        "D": D,
    }


# ------------------------------------------------------------
# 7. AUDITORIA PRELIMINAR DE VAZAMENTO
# ------------------------------------------------------------

ALVOS = {
    d: {
        x["target"]
        for divisao in DATA[d].values()
        for x in divisao
    }
    for d in DATA
}


def alvos_do_teste(g):
    texto = g["item"]
    encontrados = []

    if re.fullmatch(HAN + "+", texto):
        encontrados.append(texto)

    if " / " in texto:
        encontrados += [
            x.strip()
            for x in texto.split(" / ")
            if re.fullmatch(HAN + "+", x.strip())
        ]

    gold = g["gold_rascunho"]

    m = re.search(
        r"([\u3400-\u9fff\U00020000-\U0002a6df]+)\s*=",
        gold,
    )

    if m:
        encontrados.append(m.group(1))

    if (
        g["tarefa"] == "Expression → word"
        and re.fullmatch(HAN + "+", gold)
    ):
        encontrados.append(gold)

    if " for " in texto:
        alvo = texto.split(" for ")[-1].strip()

        if re.fullmatch(HAN + "+", alvo):
            encontrados.append(alvo)

    return sorted(set(encontrados))


LEAK = {
    g["id"]: sorted(
        ALVOS[g["tipo"]].intersection(alvos_do_teste(g))
    )
    for g in golds
}

assert not any(LEAK.values()), (
    "Sobreposicao lexical com treinamento detectada: "
    + str({k: v for k, v in LEAK.items() if v})
)

# Verificar sobreposicao de 13 tokens nos prompts.
NGRAMS = {}

for dominio in DATA:
    nome = f"{dominio}/train_instrucoes.jsonl"
    instrucoes = None

    for p in Path("/kaggle/input").rglob(
        "train_instrucoes.jsonl"
    ):
        if p.parent.name == dominio:
            instrucoes = jsonlines(p.read_bytes())
            break

    if instrucoes is None:
        for p in Path("/kaggle/input").rglob("*.zip"):
            try:
                with zipfile.ZipFile(p) as z:
                    if nome in z.namelist():
                        instrucoes = jsonlines(z.read(nome))
                        break
            except (OSError, zipfile.BadZipFile):
                pass

    assert instrucoes is not None, (
        "Faltam instrucoes para auditoria " + dominio
    )

    ngrams = set()

    for x in instrucoes:
        tokens = tok(
            x["prompt"],
            add_special_tokens=False,
        )["input_ids"]

        for i in range(max(0, len(tokens) - 12)):
            ngrams.add(tuple(tokens[i:i + 13]))

    NGRAMS[dominio] = ngrams


PROMPTFLAG = {}

for p in prompts:
    tokens = tok(
        p["prompt"],
        add_special_tokens=False,
    )["input_ids"]

    PROMPTFLAG[p["item_id"]] = any(
        tuple(tokens[i:i + 13]) in NGRAMS[p["tipo"]]
        for i in range(max(0, len(tokens) - 12))
    )


(OUT / "leakage_report.md").write_text(
    "# Auditoria preliminar XS-BNF v0.1 DRAFT\n\n"
    f"- Itens com alvo exato coincidente: "
    f"{sum(bool(x) for x in LEAK.values())}/76\n"
    f"- Prompts com sobreposicao de 13 tokens: "
    f"{sum(PROMPTFLAG.values())}/262\n"
    "- Itens sinalizados exigem revisao antes da avaliacao oficial.\n"
    "- Familias morfologicas e equivalencias oficiais: pendentes.\n"
    "- O protocolo v0.1 ainda nao esta congelado.\n",
    encoding="utf-8",
)


# ------------------------------------------------------------
# 8. CONFIGURACAO REPRODUTIVEL
# ------------------------------------------------------------

SYSTEM = (
    "Provide exactly the SWPC-BNF or SWWC-BNF answer "
    "format requested by the user. No explanation."
)

eot = tok.convert_tokens_to_ids("<|eot_id|>")

EOS = [tok.eos_token_id]

if (
    isinstance(eot, int)
    and eot >= 0
    and eot not in EOS
):
    EOS.append(eot)

CONFIG = {
    "base": BASE,
    "test_sha256": TEST_SHA,
    "gold_sha256": GOLD_SHA,
    "adapter_sha256": {
        k: v["sha"] for k, v in PESOS.items()
    },
    "seed": SEED,
    "max_new_tokens": MAX_NEW_TOKENS,
    "decoding": "greedy",
    "system_prompt": SYSTEM,
    "test_status": "DRAFT_NAO_OFICIAL",
    "transformers": transformers.__version__,
    "xgrammar": getattr(xgr, "__version__", "unknown"),
}

ASSINATURA = sha_bytes(
    json.dumps(
        CONFIG, sort_keys=True, ensure_ascii=False
    ).encode("utf-8")
)

CONFIG["signature"] = ASSINATURA

cfg = OUT / "config.yaml"

if cfg.exists():
    anterior = json.loads(cfg.read_text())

    assert anterior["signature"] == ASSINATURA, (
        "Configuracao diferente da avaliacao anterior."
    )

cfg.write_text(
    json.dumps(CONFIG, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

PRED = OUT / "predictions.jsonl"

anteriores = (
    jsonlines(PRED.read_bytes())
    if PRED.exists()
    else []
)

assert all(
    r["signature"] == ASSINATURA for r in anteriores
)

FEITOS = {
    (r["item_id"], r["condition"])
    for r in anteriores
}

assert len(FEITOS) == len(anteriores)


# ------------------------------------------------------------
# 9. INFERENCIA ORIGINAL, QLORA E XGRAMMAR
# ------------------------------------------------------------

CONDITIONS = (
    "base_free",
    "qlora_free",
    "base_xgrammar",
    "qlora_xgrammar",
)

CASES = []

for p in prompts:
    if (
        not AVALIACAO_COMPLETA
        and p["phrasing"] != "EN-A"
    ):
        continue

    for cond in CONDITIONS:
        CASES.append((p, cond))

info(
    "Total de respostas programadas:",
    len(CASES)
)

info(
    "Ja concluidas nesta rodada:",
    sum(
        (p["item_id"], cond) in FEITOS
        for p, cond in CASES
    )
)


def inferir(p, cond):
    dominio = p["tipo"]

    treinado = cond.startswith("qlora")
    xgrammar = cond.endswith("xgrammar")

    if treinado:
        model.set_adapter(
            "P09" if dominio == "SWWC" else "P10"
        )

    mensagens = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": p["prompt"]},
    ]

    texto = tok.apply_chat_template(
        mensagens,
        tokenize=False,
        add_generation_prompt=True,
    )

    entradas = tok(
        texto,
        return_tensors="pt",
        add_special_tokens=False,
    ).to("cuda:0")

    parametros = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": False,
        "num_beams": 1,
        "use_cache": True,
        "eos_token_id": EOS,
        "pad_token_id": tok.eos_token_id,
    }

    if xgrammar:
        parametros["logits_processor"] = [
            LogitsProcessor(
                COMPILED[(dominio, p["tarefa"])]
            )
        ]

    inicio = time.time()

    with torch.inference_mode():
        if treinado:
            output = model.generate(
                **entradas, **parametros
            )
        else:
            with model.disable_adapter():
                output = model.generate(
                    **entradas, **parametros
                )

    ids = output[
        0, entradas["input_ids"].shape[1]:
    ]

    raw = tok.decode(
        ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    resposta = extrair(raw, p["tarefa"])

    registro = {
        "signature": ASSINATURA,
        "item_id": p["item_id"],
        "source_id": p["source_id"],
        "domain": dominio,
        "condition": cond,
        "set": p["set"],
        "phrasing": p["phrasing"],
        "task": p["tarefa"],
        "group": p["grupo"],
        "target": p["item"],
        "prompt": p["prompt"],
        "gold_DRAFT": resposta_esperada(
            G[p["source_id"]]
        ),
        "gold_warning": G[p["source_id"]][
            "nota_professor"
        ],
        "raw_output": raw,
        "extracted": resposta,
        "n_tokens": int(ids.numel()),
        "hit_limit": bool(
            len(ids) >= MAX_NEW_TOKENS
            and int(ids[-1]) not in EOS
        ),
        "time_s": round(time.time() - inicio, 2),
        "lexical_leak": LEAK[p["source_id"]],
        "prompt_13token_overlap": (
            PROMPTFLAG[p["item_id"]]
        ),
    }

    registro.update(pontuar(registro))

    return registro


executadas_agora = 0

try:
    for p, cond in CASES:
        chave = (p["item_id"], cond)

        if chave in FEITOS:
            continue

        registro = inferir(p, cond)

        with PRED.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    registro, ensure_ascii=False
                ) + "\n"
            )
            f.flush()

        FEITOS.add(chave)
        executadas_agora += 1

        if executadas_agora % BACKUP_CADA == 0:
            backup()

            info(
                f"{len(FEITOS)} respostas acumuladas.",
                "Backup:", ZIP
            )

except BaseException:
    backup()
    info("Execucao interrompida. ZIP parcial:", ZIP)
    raise


# ------------------------------------------------------------
# 10. METRICAS E INTERVALOS DE CONFIANCA
# ------------------------------------------------------------

RESULTADOS = jsonlines(PRED.read_bytes())


def wilson(k, n):
    if not n:
        return None

    z = 1.96
    p = k / n
    den = 1 + z * z / n

    centro = (p + z * z / (2 * n)) / den

    margem = z * math.sqrt(
        p * (1 - p) / n
        + z * z / (4 * n * n)
    ) / den

    return [
        round(centro - margem, 4),
        round(centro + margem, 4),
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

        if valores:
            k = sum(valores)
            n = len(valores)

            saida[metrica] = {
                "k": k,
                "n": n,
                "rate": round(k / n, 4),
                "wilson95": wilson(k, n),
            }

    return saida


RESUMO = {}

for dominio in DATA:
    RESUMO[dominio] = {}

    for cond in CONDITIONS:
        dados = [
            r for r in RESULTADOS
            if r["domain"] == dominio
            and r["condition"] == cond
        ]

        RESUMO[dominio][cond] = {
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
            },
        }


(OUT / "scores.json").write_text(
    json.dumps(
        RESUMO, ensure_ascii=False, indent=2
    ),
    encoding="utf-8",
)


with (OUT / "comparacao.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    w = csv.writer(f)

    w.writerow([
        "id", "dominio", "condicao", "tarefa",
        "grupo", "gold_DRAFT", "resposta",
        "exact", "S", "C", "J", "F", "D",
        "leak_13tokens",
    ])

    for r in RESULTADOS:
        w.writerow([
            r["item_id"],
            r["domain"],
            r["condition"],
            r["task"],
            r["group"],
            r["gold_DRAFT"],
            r["extracted"],
            r["exact"],
            r["S"],
            r["C"],
            r["J"],
            r["F"],
            r["D"],
            r["prompt_13token_overlap"],
        ])


# ------------------------------------------------------------
# 11. ARQUIVO FINAL
# ------------------------------------------------------------

backup()

info(
    "AVALIACAO CONCLUIDA:",
    len(RESULTADOS),
    "respostas"
)

for dominio in RESUMO:
    for cond, valor in RESUMO[dominio].items():
        total = valor["overall"]

        info(
            dominio,
            cond,
            "Exact:",
            total.get("exact", {}).get("rate"),
            "Formato:",
            total.get("F", {}).get("rate"),
        )

info("ARQUIVO FINAL:", ZIP)
info(
    "Tamanho MB:",
    round(ZIP.stat().st_size / 1048576, 2)
)

display(FileLink(str(ZIP)))
