# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 36


# ============================================================
# XS-BNF v0.1 — EN-A COM XGRAMMAR
# 76 perguntas; 152 respostas
# Base vs P05 (SWPC) / Base vs P06 (SWWC)
# Sem treinamento e sem gabaritos na geração.
# ============================================================

import os
import sys
import gc
import json
import hashlib
import zipfile
import subprocess
import importlib.util
from pathlib import Path

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

SAIDA = Path(
    "/kaggle/working/XS_BNF_v01_ENA_com_XGrammar"
)

ZIP = Path(
    "/kaggle/working/XS_BNF_v01_ENA_com_XGrammar.zip"
)

MAX_TOKENS = 512

SISTEMA = (
    "Follow the task exactly. Give only the requested "
    "answer, without explanation or extra examples."
)

SHA_ENA = (
    "890b9ad7cb2d2dd7f8058b7b8cd4e5ace8cae3cc9456a673c9ad8d74763a834e"
)

SHA_PREP = (
    "2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641"
)

HASHES = {
    "SWPC": (
        "10dba82b14d615ddb9b2257a3ae7eecbac81855b069cec1399436104c6d05d5b"
    ),
    "SWWC": (
        "e90753f60250bfef172679fe391556f2d100345706c9b4aae2185005d1a789b9"
    )
}

def sha(dados):
    return hashlib.sha256(dados).hexdigest()

def ler(dados):
    return [
        json.loads(linha)
        for linha in dados.decode("utf-8").splitlines()
        if linha.strip()
    ]

# ============================================================
# 1. LOCALIZAR AS MESMAS PERGUNTAS DA AVALIACAO ANTERIOR
# ============================================================

fontes = [
    Path(
        "/kaggle/working/XS_BNF_v01_ENA_sem_XGrammar/"
        "prompts_ENA.jsonl"
    ),
    Path(
        "/kaggle/working/XS_BNF_v01_preparacao/"
        "prompts_sem_gabarito.jsonl"
    )
]

fontes += list(
    Path("/kaggle/input").rglob("prompts_ENA.jsonl")
)

fontes += list(
    Path("/kaggle/input").rglob("prompts_sem_gabarito.jsonl")
)

conteudo = None

for p in fontes:
    if p.is_file():
        dados = p.read_bytes()

        if sha(dados) in (SHA_ENA, SHA_PREP):
            conteudo = dados
            break

if conteudo is None:

    arquivos_zip = (
        list(Path("/kaggle/working").glob("XS_BNF*.zip"))
        + list(Path("/kaggle/input").rglob("XS_BNF*.zip"))
    )

    for p in arquivos_zip:

        try:
            with zipfile.ZipFile(p) as z:

                for nome, esperado in (
                    ("prompts_ENA.jsonl", SHA_ENA),
                    ("prompts_sem_gabarito.jsonl", SHA_PREP)
                ):

                    if nome in z.namelist():

                        dados = z.read(nome)

                        if sha(dados) == esperado:
                            conteudo = dados
                            break

            if conteudo is not None:
                break

        except (OSError, zipfile.BadZipFile):
            continue

assert conteudo is not None, (
    "Preparacao corrigida nao encontrada. "
    "Adicione o ZIP da preparacao ou da avaliacao "
    "anterior em Add Input. Nao repita treinamento."
)

casos = [
    x for x in ler(conteudo)
    if x["phrasing"] == "EN-A"
]

assert len(casos) == 76

assert len({
    x["item_id"] for x in casos
}) == 76

assert sum(
    x["tipo"] == "SWPC" for x in casos
) == 34

assert sum(
    x["tipo"] == "SWWC" for x in casos
) == 42

assert all(
    "gold_draft" not in x and "check" not in x
    for x in casos
)

# ============================================================
# 2. LOCALIZAR OS ADAPTADORES P05 E P06 PELO SHA-256
# ============================================================

def achar_adaptadores():

    encontrados = {}

    for raiz in (
        "/kaggle/working",
        "/kaggle/input"
    ):

        for cfg in Path(raiz).rglob(
            "adapter_config.json"
        ):

            pesos = (
                cfg.parent / "adapter_model.safetensors"
            )

            if not pesos.is_file():
                continue

            soma = sha(pesos.read_bytes())

            for tipo, esperado in HASHES.items():

                if soma == esperado:
                    encontrados[tipo] = cfg.parent

    if len(encontrados) == 2:
        return encontrados

    arquivos_zip = (
        list(Path("/kaggle/working").glob("Piloto*.zip"))
        + list(Path("/kaggle/input").rglob("*.zip"))
    )

    for p in arquivos_zip:

        if "piloto" not in p.name.lower():
            continue

        try:
            with zipfile.ZipFile(p) as z:

                nomes = z.namelist()

                pesos = [
                    n for n in nomes
                    if n.endswith("adapter_model.safetensors")
                ]

                for membro in pesos:

                    soma = sha(z.read(membro))

                    tipo = next(
                        (
                            t for t, esperado in HASHES.items()
                            if soma == esperado
                        ),
                        None
                    )

                    if tipo is None or tipo in encontrados:
                        continue

                    prefixo = membro[
                        :-len("adapter_model.safetensors")
                    ]

                    destino = (
                        Path("/kaggle/working/XS_BNF_adaptadores")
                        / tipo
                    )

                    destino.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    for nome in (
                        "adapter_model.safetensors",
                        "adapter_config.json"
                    ):

                        origem = prefixo + nome

                        if origem in nomes:
                            (destino / nome).write_bytes(
                                z.read(origem)
                            )

                    if (
                        destino / "adapter_config.json"
                    ).is_file():

                        encontrados[tipo] = destino

        except (OSError, zipfile.BadZipFile):
            continue

        if len(encontrados) == 2:
            break

    return encontrados

adaptadores = achar_adaptadores()

assert set(adaptadores) == {"SWPC", "SWWC"}, (
    "Adaptador P05 ou P06 ausente em Add Input. "
    "Nao repita os treinamentos."
)

# ============================================================
# 3. DEPENDENCIAS E GPU
# ============================================================

for modulo, pacote in (
    ("bitsandbytes", "bitsandbytes"),
    ("peft", "peft"),
    ("xgrammar", "xgrammar==0.2.9")
):

    if importlib.util.find_spec(modulo) is None:

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            pacote
        ])

import torch
import xgrammar as xgr

from xgrammar.contrib.hf import LogitsProcessor
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from peft import PeftModel
from tqdm.auto import tqdm
from kaggle_secrets import UserSecretsClient
from IPython.display import display, FileLink
from importlib.metadata import version as versao

assert torch.cuda.is_available(), (
    "Ative GPU T4."
)

TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if not TOKEN:
    TOKEN = UserSecretsClient().get_secret("HF_TOKEN")

assert TOKEN, "Configure HF_TOKEN no Kaggle."

tokenizer = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

tokenizer.pad_token = (
    tokenizer.pad_token or tokenizer.eos_token
)

info = xgr.TokenizerInfo.from_huggingface(
    tokenizer,
    vocab_size=AutoConfig.from_pretrained(
        BASE,
        token=TOKEN
    ).vocab_size
)

compilador = xgr.GrammarCompiler(info)

# ============================================================
# 4. GRAMATICAS POR TIPO DE TAREFA
# Nao utilizam gabaritos nem caracteres de resposta.
# ============================================================

def construir_gramatica(tipo, tarefa):

    swpc = tipo == "SWPC"

    linhas = [
        r"hz ::= [\u3400-\u9fff]",
        "word ::= hz{1,6}",
        (
            "leaf ::= hz | [A-Za-z] [A-Za-z]"
            if swpc
            else "leaf ::= hz"
        )
    ]

    if swpc:

        linhas.append(
            'op ::= "LR/" | "LR‡" | "TB/" | "TB‡"'
        )

    else:

        linhas.append(
            'op ::= "VO/" | "RC/" | "MH/" | '
            '"CO-ANT/" | "CO-SYN/" | "PRE/" | '
            '"SUF/" | "RED2/" | "TRY/" | '
            '"REP/" | "CO/"'
        )

    regra = 'e1 ::= op "<" leaf "," leaf ">"'

    if not swpc:
        regra += ' | "LEX"'

    linhas.append(regra)

    for n in range(2, 6):

        linhas.append(
            f"a{n-1} ::= leaf | e{n-1}"
        )

        regra = (
            f'e{n} ::= op "<" a{n-1} '
            f'"," a{n-1} ">"'
        )

        if not swpc:

            regra += (
                f' | "PRA/<" e{n-1} ">" | "LEX"'
            )

        linhas.append(regra)

    if tarefa == "VALID/INVALID + fix":

        raiz = '"VALID; -" | "INVALID; " e5'

    elif tarefa == "Parse both + YES/NO":

        raiz = (
            'e5 "; " e5 "; " ("YES" | "NO")'
        )

    elif tarefa == "Expression → word":

        raiz = "word"

    elif swpc and tarefa == "Generate + name":

        raiz = '(hz | "?") " = " e5'

    elif swpc:

        raiz = 'hz " = " e5'

    else:

        raiz = 'word " = " e5'

    return (
        "root ::= " + raiz
        + "\n"
        + "\n".join(linhas)
    )

gramaticas = {}
compiladas = {}

for caso in casos:

    chave = (
        caso["tipo"],
        caso["tarefa"]
    )

    if chave not in compiladas:

        texto = construir_gramatica(*chave)

        compiladas[chave] = (
            compilador.compile_grammar(texto)
        )

        gramaticas[str(chave)] = texto

print(
    "XGrammar:", versao("xgrammar"),
    "| gramaticas compiladas:", len(compiladas)
)

print(
    "Perguntas:", len(casos),
    "| adaptadores:", {
        k: str(v)
        for k, v in adaptadores.items()
    }
)

# ============================================================
# 5. CONFIGURACAO E REGISTROS REPRODUZIVEIS
# ============================================================

SAIDA.mkdir(
    parents=True,
    exist_ok=True
)

config = {
    "protocolo": "XS-BNF v0.1 DRAFT",
    "model": BASE,
    "modo": "EN-A com XGrammar",
    "sha_prompts_ENA": SHA_ENA,
    "sha_preparacao": SHA_PREP,
    "sha_adaptadores": HASHES,
    "system": SISTEMA,
    "max_new_tokens": MAX_TOKENS,
    "greedy": True,
    "seed": 42,
    "xgrammar_version": versao("xgrammar"),
    "sha_gramaticas": {
        k: sha(v.encode())
        for k, v in gramaticas.items()
    },
    "status": (
        "exploratorio, sem gold oficial, "
        "sem auditoria completa"
    )
}

assinatura = sha(
    json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False
    ).encode()
)

config["assinatura"] = assinatura

arquivo_config = SAIDA / "config.json"

if arquivo_config.exists():

    assert json.loads(
        arquivo_config.read_text(
            encoding="utf-8"
        )
    ) == config, (
        "Configuracao anterior diferente."
    )

arquivo_config.write_text(
    json.dumps(
        config,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(SAIDA / "prompts_ENA.jsonl").write_text(
    "".join(
        json.dumps(
            x,
            ensure_ascii=False
        ) + "\n"
        for x in casos
    ),
    encoding="utf-8"
)

(SAIDA / "gramaticas.json").write_text(
    json.dumps(
        gramaticas,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

# ============================================================
# 6. SALVAMENTO PROGRESSIVO DOS RESULTADOS
# ============================================================

def empacotar():

    temporario = ZIP.with_suffix(".zip.tmp")

    with zipfile.ZipFile(
        temporario,
        "w",
        zipfile.ZIP_DEFLATED
    ) as z:

        for arquivo in sorted(SAIDA.iterdir()):

            if arquivo.is_file():

                z.write(
                    arquivo,
                    arcname=arquivo.name
                )

    os.replace(
        temporario,
        ZIP
    )

def pendentes(nome, grupo):

    arquivo = SAIDA / (
        nome + ".jsonl"
    )

    registros = (
        ler(arquivo.read_bytes())
        if arquivo.is_file()
        else []
    )

    assert all(
        r["assinatura"] == assinatura
        for r in registros
    )

    ids = [
        r["item_id"] for r in registros
    ]

    assert len(ids) == len(set(ids)), (
        "IDs duplicados."
    )

    ids_validos = {
        r["item_id"] for r in grupo
    }

    assert set(ids).issubset(ids_validos)

    return [
        r for r in grupo
        if r["item_id"] not in set(ids)
    ]

# ============================================================
# 7. FUNCAO DE AVALIACAO
# ============================================================

fim_ids = [
    tokenizer.eos_token_id
]

eot = tokenizer.convert_tokens_to_ids(
    "<|eot_id|>"
)

if (
    isinstance(eot, int)
    and eot >= 0
    and eot not in fim_ids
):
    fim_ids.append(eot)

def avaliar(modelo, nome, grupo):

    faltam = pendentes(
        nome,
        grupo
    )

    print(
        f"{nome}: "
        f"{len(grupo)-len(faltam)}/{len(grupo)} "
        "ja salvos"
    )

    arquivo = SAIDA / (
        nome + ".jsonl"
    )

    for caso in tqdm(faltam, desc=nome):

        texto = tokenizer.apply_chat_template(
            [
                {
                    "role": "system",
                    "content": SISTEMA
                },
                {
                    "role": "user",
                    "content": caso["prompt"]
                }
            ],
            tokenize=False,
            add_generation_prompt=True
        )

        entrada = tokenizer(
            texto,
            add_special_tokens=False,
            return_tensors="pt"
        ).to("cuda:0")

        chave = (
            caso["tipo"],
            caso["tarefa"]
        )

        # Um processador novo para cada resposta.
        processador = LogitsProcessor(
            compiladas[chave]
        )

        with torch.inference_mode():

            saida = modelo.generate(
                **entrada,
                max_new_tokens=MAX_TOKENS,
                do_sample=False,
                num_beams=1,
                logits_processor=[processador],
                eos_token_id=fim_ids,
                pad_token_id=tokenizer.eos_token_id
            )

        tokens = saida[
            0,
            entrada["input_ids"].shape[1]:
        ]

        resposta = tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ).strip()

        n_tokens = int(tokens.numel())

        registro = {
            "assinatura": assinatura,
            "item_id": caso["item_id"],
            "source_id": caso["source_id"],
            "set": caso["set"],
            "phrasing": "EN-A",
            "tipo": caso["tipo"],
            "tarefa": caso["tarefa"],
            "model": nome,
            "prompt": caso["prompt"],
            "raw_output": resposta,
            "n_tokens": n_tokens,
            "limit_hit": (
                n_tokens >= MAX_TOKENS
                and int(tokens[-1]) not in fim_ids
            ),
            "gramatica": str(chave),
            "gold": None,
            "S": None,
            "C": None,
            "J": None,
            "F": None,
            "D": None
        }

        with arquivo.open(
            "a",
            encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    registro,
                    ensure_ascii=False
                ) + "\n"
            )

        # Atualiza o ZIP depois de cada resposta.
        empacotar()

    assert not pendentes(
        nome,
        grupo
    )

# ============================================================
# 8. AVALIAR SWPC E SWWC INDEPENDENTEMENTE
# ============================================================

torch.manual_seed(42)

for tipo, piloto in (
    ("SWPC", "P05"),
    ("SWWC", "P06")
):

    grupo = [
        c for c in casos
        if c["tipo"] == tipo
    ]

    nome_base = "base_" + tipo
    nome_treinado = piloto + "_" + tipo

    if (
        not pendentes(nome_base, grupo)
        and not pendentes(nome_treinado, grupo)
    ):
        continue

    for nome in (
        "modelo_base",
        "modelo_p05",
        "modelo_p06",
        "modelo_qlora"
    ):
        globals().pop(nome, None)

    gc.collect()
    torch.cuda.empty_cache()

    print(
        f"\n{tipo}: carregando Llama original..."
    )

    modelo = AutoModelForCausalLM.from_pretrained(
        BASE,
        token=TOKEN,
        device_map={"": 0},
        dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        ),
        low_cpu_mem_usage=True,
        attn_implementation="eager"
    )

    modelo.eval()

    # Llama original + XGrammar
    if pendentes(nome_base, grupo):

        avaliar(
            modelo,
            nome_base,
            grupo
        )

    # Llama treinado + XGrammar
    if pendentes(nome_treinado, grupo):

        ajustado = PeftModel.from_pretrained(
            modelo,
            str(adaptadores[tipo]),
            is_trainable=False
        )

        ajustado.eval()

        avaliar(
            ajustado,
            nome_treinado,
            grupo
        )

        del ajustado

    del modelo

    gc.collect()
    torch.cuda.empty_cache()

# ============================================================
# 9. CONSOLIDAR RESULTADOS
# ============================================================

resumo = {}

for nome in (
    "base_SWPC",
    "P05_SWPC",
    "base_SWWC",
    "P06_SWWC"
):

    registros = ler(
        (SAIDA / (nome + ".jsonl")).read_bytes()
    )

    resumo[nome] = {
        "n": len(registros),
        "tokens_medios": round(
            sum(
                r["n_tokens"] for r in registros
            ) / len(registros),
            2
        ),
        "limites_atingidos": sum(
            r["limit_hit"] for r in registros
        ),
        "respostas_distintas": len({
            r["raw_output"]
            for r in registros
        })
    }

(SAIDA / "resumo.json").write_text(
    json.dumps(
        resumo,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

empacotar()

print(
    "\nXS-BNF EN-A COM XGRAMMAR CONCLUIDA"
)

print("Total esperado: 152 respostas")

for nome, valores in resumo.items():
    print(nome, ":", valores)

print("\nZIP:", ZIP)

display(FileLink(str(ZIP)))
