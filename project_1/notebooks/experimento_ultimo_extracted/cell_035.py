# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 35


# ============================================================
# XS-BNF v0.1 — AVALIACAO EN-A SEM XGRAMMAR
# 34 SWPC + 42 SWWC = 76 perguntas
# Base vs P05 (SWPC) e Base vs P06 (SWWC)
# Nao treina modelos nem calcula notas oficiais.
# ============================================================

import os
import sys
import gc
import json
import hashlib
import zipfile
import subprocess
import importlib.util
import shutil
from pathlib import Path

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

PASTA = Path(
    "/kaggle/working/XS_BNF_v01_ENA_sem_XGrammar"
)

ZIP_SAIDA = Path(
    "/kaggle/working/XS_BNF_v01_ENA_sem_XGrammar.zip"
)

MAX_TOKENS = 512

SISTEMA = (
    "Follow the task exactly. Give only the requested "
    "answer, without explanation or extra examples."
)

SHA_PROMPTS = (
    "2d9d03acd96f35b254ace552a67831865"
    "f301defe73f83d7cbdfffd262168641"
)

HASHES = {
    "SWPC": (
        "10dba82b14d615ddb9b2257a3ae7eecbac81855b"
        "069cec1399436104c6d05d5b"
    ),
    "SWWC": (
        "e90753f60250bfef172679fe391556f2d1003457"
        "06c9b4aae2185005d1a789b9"
    )
}

def sha_bytes(dados):
    return hashlib.sha256(dados).hexdigest()

def ler_jsonl(dados):
    return [
        json.loads(s)
        for s in dados.decode("utf-8").splitlines()
        if s.strip()
    ]

# 1. LOCALIZAR A PREPARACAO CORRIGIDA

fontes = [
    Path(
        "/kaggle/working/XS_BNF_v01_preparacao.zip"
    )
]

fontes += list(
    Path("/kaggle/input").rglob(
        "XS_BNF_v01_preparacao.zip"
    )
)

zip_entrada = next(
    (p for p in fontes if p.is_file()),
    None
)

if zip_entrada:

    with zipfile.ZipFile(zip_entrada) as z:
        dados = z.read(
            "prompts_sem_gabarito.jsonl"
        )

else:

    arquivo = Path(
        "/kaggle/working/XS_BNF_v01_preparacao/"
        "prompts_sem_gabarito.jsonl"
    )

    assert arquivo.is_file(), (
        "Execute a preparacao corrigida "
        "ou adicione o ZIP em Add Input."
    )

    dados = arquivo.read_bytes()

assert sha_bytes(dados) == SHA_PROMPTS, (
    "ZIP diferente da versao corrigida."
)

registros = ler_jsonl(dados)

assert len(registros) == 262

assert len({
    x["item_id"] for x in registros
}) == 262

assert all(
    "gold_draft" not in x
    and "check" not in x
    for x in registros
)

casos = [
    x for x in registros
    if x["phrasing"] == "EN-A"
]

assert len(casos) == 76

assert sum(
    x["tipo"] == "SWPC"
    for x in casos
) == 34

assert sum(
    x["tipo"] == "SWWC"
    for x in casos
) == 42

print(
    "Preparacao corrigida: "
    "76 perguntas EN-A (34 SWPC; 42 SWWC)."
)

# 2. LOCALIZAR ADAPTADORES P05 E P06

def achar_adaptadores():

    encontrados = {}

    for raiz in (
        "/kaggle/input",
        "/kaggle/working"
    ):

        for conf in Path(raiz).rglob(
            "adapter_config.json"
        ):

            pesos = (
                conf.parent
                / "adapter_model.safetensors"
            )

            if not pesos.is_file():
                continue

            soma = sha_bytes(
                pesos.read_bytes()
            )

            for tipo, esperado in HASHES.items():

                if soma == esperado:
                    encontrados[tipo] = conf.parent

    return encontrados

adaptadores = achar_adaptadores()

# Aceita adaptadores que estejam em arquivos ZIP.

if len(adaptadores) < 2:

    zips = list(
        Path("/kaggle/input").rglob("*.zip")
    )

    zips += list(
        Path("/kaggle/working").glob(
            "Piloto_0*.zip"
        )
    )

    for arquivo_zip in zips:

        nome = arquivo_zip.name.lower().replace(
            "-", "_"
        )

        for tipo, piloto in (
            ("SWPC", "05"),
            ("SWWC", "06")
        ):

            if tipo in adaptadores:
                continue

            if f"piloto_{piloto}" not in nome:
                continue

            with zipfile.ZipFile(arquivo_zip) as z:

                membros = [
                    m for m in z.namelist()
                    if "/adapter_final/" in "/" + m
                ]

                destino = Path(
                    f"/kaggle/working/"
                    f"XS_BNF_adapter_{tipo}"
                )

                for membro in membros:

                    if membro.endswith("/"):
                        continue

                    relativo = membro.split(
                        "adapter_final/", 1
                    )[-1]

                    if (
                        not relativo
                        or "/" in relativo
                        or relativo.startswith(".")
                    ):
                        continue

                    alvo = destino / relativo

                    alvo.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    with z.open(membro) as src:
                        with alvo.open("wb") as dst:
                            shutil.copyfileobj(
                                src, dst
                            )

            pesos = (
                destino
                / "adapter_model.safetensors"
            )

            if (
                pesos.is_file()
                and sha_bytes(
                    pesos.read_bytes()
                ) == HASHES[tipo]
            ):
                adaptadores[tipo] = destino

assert set(adaptadores) == {
    "SWPC", "SWWC"
}, (
    "Faltam os adaptadores P05 ou P06. "
    "Adicione-os em Add Input. "
    "Nao repita os treinamentos."
)

for tipo, pasta in adaptadores.items():
    print(f"Adaptador {tipo}: {pasta}")

# 3. BIBLIOTECAS E GPU

for modulo, pacote in (
    ("bitsandbytes", "bitsandbytes"),
    ("peft", "peft")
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

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel
from tqdm.auto import tqdm
from kaggle_secrets import UserSecretsClient
from IPython.display import display, FileLink

assert torch.cuda.is_available(), (
    "Ative GPU T4 no Kaggle."
)

TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if not TOKEN:

    try:
        TOKEN = UserSecretsClient().get_secret(
            "HF_TOKEN"
        )
    except Exception:
        pass

assert TOKEN, (
    "Configure HF_TOKEN nos Secrets do Kaggle."
)

tokenizer = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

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

torch.manual_seed(42)

# 4. CONFIGURACAO REPRODUZIVEL

PASTA.mkdir(
    parents=True,
    exist_ok=True
)

config = {
    "protocolo": "XS-BNF v0.1 DRAFT",
    "perguntas": "76 EN-A",
    "sha256_prompts_sem_gabarito": SHA_PROMPTS,
    "modelo_base": BASE,
    "adaptadores_sha256": HASHES,
    "prompt_sistema": SISTEMA,
    "max_new_tokens": MAX_TOKENS,
    "decodificacao": "greedy",
    "semente": 42,
    "gramatica": "SEM XGrammar",
    "status": (
        "EXPLORATORIO; sem metricas oficiais; "
        "auditoria de vazamento pendente"
    )
}

assinatura = sha_bytes(
    json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False
    ).encode()
)

config["assinatura"] = assinatura

cfg_path = PASTA / "config.json"

if cfg_path.is_file():

    assert json.loads(
        cfg_path.read_text(encoding="utf-8")
    ) == config, (
        "Pasta com outra configuracao."
    )

cfg_path.write_text(
    json.dumps(
        config,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(PASTA / "prompts_ENA.jsonl").write_text(
    "".join(
        json.dumps(
            c,
            ensure_ascii=False
        ) + "\n"
        for c in casos
    ),
    encoding="utf-8"
)

# 5. SALVAR RESULTADOS PARCIAIS

def salvar_zip():

    with zipfile.ZipFile(
        ZIP_SAIDA,
        "w",
        zipfile.ZIP_DEFLATED
    ) as z:

        for arquivo in sorted(
            PASTA.iterdir()
        ):

            if arquivo.is_file():

                z.write(
                    arquivo,
                    arcname=arquivo.name
                )

def resultados(nome):

    p = PASTA / (nome + ".jsonl")

    if p.is_file():
        return ler_jsonl(
            p.read_bytes()
        )

    return []

def faltantes(nome, grupo):

    anteriores = resultados(nome)

    assert all(
        x.get("assinatura") == assinatura
        for x in anteriores
    ), "Resultados de outra rodada."

    feitos = [
        x["item_id"]
        for x in anteriores
    ]

    assert len(feitos) == len(
        set(feitos)
    ), "Respostas duplicadas."

    esperados = {
        x["item_id"]
        for x in grupo
    }

    assert set(feitos).issubset(
        esperados
    ), "Resultados de outro grupo."

    return [
        c for c in grupo
        if c["item_id"] not in set(feitos)
    ]

# 6. FUNCAO DE AVALIACAO

def avaliar(modelo, nome, grupo):

    pendentes = faltantes(
        nome, grupo
    )

    print(
        f"\n{nome}: "
        f"{len(grupo)-len(pendentes)}/"
        f"{len(grupo)} respondidos."
    )

    arquivo = PASTA / (
        nome + ".jsonl"
    )

    for item in tqdm(
        pendentes,
        desc=nome
    ):

        mensagens = [
            {
                "role": "system",
                "content": SISTEMA
            },
            {
                "role": "user",
                "content": item["prompt"]
            }
        ]

        texto = tokenizer.apply_chat_template(
            mensagens,
            tokenize=False,
            add_generation_prompt=True
        )

        entrada = tokenizer(
            texto,
            add_special_tokens=False,
            return_tensors="pt"
        ).to("cuda:0")

        with torch.inference_mode():

            saida = modelo.generate(
                **entrada,
                do_sample=False,
                num_beams=1,
                max_new_tokens=MAX_TOKENS,
                eos_token_id=fim_ids,
                pad_token_id=tokenizer.eos_token_id
            )

        tokens = saida[
            0,
            entrada["input_ids"].shape[1]:
        ]

        n = int(
            tokens.numel()
        )

        bruto = tokenizer.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        registro = {
            "assinatura": assinatura,
            "item_id": item["item_id"],
            "source_id": item["source_id"],
            "set": item["set"],
            "phrasing": "EN-A",
            "tipo": item["tipo"],
            "tarefa": item["tarefa"],
            "model": nome,
            "prompt": item["prompt"],
            "raw_output": bruto,
            "n_tokens": n,
            "limit_hit": (
                n >= MAX_TOKENS
                and (
                    n == 0
                    or int(tokens[-1]) not in fim_ids
                )
            ),
            "extracted": None,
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

        # Preserva os resultados apos cada pergunta.
        salvar_zip()

    assert not faltantes(
        nome, grupo
    ), f"{nome}: avaliacao incompleta."

# 7. AVALIAR OS DOIS DOMINIOS

for tipo, piloto in (
    ("SWPC", "P05"),
    ("SWWC", "P06")
):

    grupo = [
        x for x in casos
        if x["tipo"] == tipo
    ]

    nome_base = f"base_{tipo}"
    nome_ft = f"{piloto}_{tipo}"

    if (
        not faltantes(nome_base, grupo)
        and not faltantes(nome_ft, grupo)
    ):

        print(
            f"{tipo}: avaliacao ja completa."
        )
        continue

    for variavel in (
        "modelo",
        "modelo_base",
        "modelo_p05",
        "modelo_p06",
        "modelo_qlora"
    ):

        globals().pop(
            variavel, None
        )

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

    # Llama original
    if faltantes(nome_base, grupo):

        avaliar(
            modelo,
            nome_base,
            grupo
        )

    # Llama treinado
    if faltantes(nome_ft, grupo):

        ajustado = PeftModel.from_pretrained(
            modelo,
            str(adaptadores[tipo]),
            is_trainable=False
        )

        ajustado.eval()

        avaliar(
            ajustado,
            nome_ft,
            grupo
        )

        del ajustado

    del modelo

    gc.collect()
    torch.cuda.empty_cache()

# 8. RESULTADO FINAL

salvar_zip()

print(
    "\nAVALIACAO EN-A CONCLUIDA — SEM XGRAMMAR"
)

for nome in (
    "base_SWPC",
    "P05_SWPC",
    "base_SWWC",
    "P06_SWWC"
):

    rs = resultados(nome)

    media = (
        sum(
            x["n_tokens"]
            for x in rs
        ) / len(rs)
        if rs else 0
    )

    limites = sum(
        x["limit_hit"]
        for x in rs
    )

    print(
        f"{nome}: {len(rs)} respostas; "
        f"media {media:.1f} tokens; "
        f"limite atingido: {limites}"
    )

print("\nZIP:", ZIP_SAIDA)

display(
    FileLink(str(ZIP_SAIDA))
)
