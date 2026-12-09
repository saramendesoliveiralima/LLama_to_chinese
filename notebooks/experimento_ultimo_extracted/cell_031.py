# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 31


# ============================================================
# PILOTO 06 — AVALIACAO SWWC SEM XGRAMMAR
# Llama original vs. Llama + QLoRA P06
# Uma celula independente. Nao executa treinamento.
# ============================================================

import os
import sys
import gc
import json
import csv
import hashlib
import zipfile
import shutil
import subprocess
import importlib.util
from pathlib import Path
from datetime import datetime, timezone

# 1. Dependencias

for pacote, especificacao in [
    ("bitsandbytes", "bitsandbytes==0.49.0"),
    ("peft", "peft")
]:
    if importlib.util.find_spec(pacote) is None:
        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", especificacao
        ])

import torch
from tqdm.auto import tqdm
from kaggle_secrets import UserSecretsClient
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from transformers.utils import is_bitsandbytes_available
from peft import PeftModel
from IPython.display import display, FileLink

# 2. Configuracoes

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

FONTE = Path(
    "/kaggle/input/datasets/gabrielgasg/"
    "llama3-piloto04-swpc-swwc"
)

TESTE = FONTE / "03_teste_estrutural_perguntas.jsonl"
TREINO = FONTE / "02_treino_experimental_swpc_swwc.jsonl"

SAIDA = Path(
    "/kaggle/working/Avaliacao_P06_SWWC_sem_XGrammar"
)

ARQUIVO_ZIP = Path(
    "/kaggle/working/Avaliacao_P06_SWWC_sem_XGrammar.zip"
)

MAX_NOVOS_TOKENS = 512
SEMENTE = 42

SISTEMA = (
    "Siga exatamente o formato solicitado na pergunta. "
    "Quando for exigida uma expressao SWWC-BNF, "
    "preserve os operadores, simbolos e parenteses "
    "estruturais. Nao acrescente exemplos."
)

HASH_TESTE = (
    "09f3b2d2ddeab5e16e688bc7b9e0015"
    "a8f7108e6f65981986464f152e181ec26"
)

HASH_TREINO_P06 = (
    "0d31d27b46f328a67c9e5290a932cb2"
    "e856e0b743e88e42859e0d519a3b6373c"
)

EXCLUIDOS = {
    "看见", "吃饭", "读书", "打破", "桌子"
}

assert torch.cuda.is_available(), "Ative GPU T4."

assert is_bitsandbytes_available(), (
    "bitsandbytes nao reconhecido. "
    "Reinicie a sessao Python."
)

assert TESTE.is_file() and TREINO.is_file(), (
    "Conecte o dataset llama3-piloto04-swpc-swwc."
)

def ler_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [
            json.loads(linha)
            for linha in f
            if linha.strip()
        ]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

# 3. Verificar os testes

assert sha(TESTE) == HASH_TESTE, (
    "Arquivo de testes diferente do utilizado no P05."
)

itens = [
    x for x in ler_jsonl(TESTE)
    if x.get("tipo") == "SWWC"
]

assert len(itens) == 18, (
    f"Esperados 18 testes SWWC, encontrados {len(itens)}."
)

assert len({str(x["id"]) for x in itens}) == 18

originais = ler_jsonl(TREINO)

alvos_treinados = {
    str(x["metadata"]["item"])
    for x in originais
    if x.get("metadata", {}).get("tipo") == "SWWC"
} - EXCLUIDOS

assert len(alvos_treinados) == 25

alvos_teste = {
    str(x["item"]) for x in itens
}

assert not (alvos_treinados & alvos_teste), (
    "Sobreposicao entre treino e teste SWWC."
)

# 4. Localizar adaptador P06

def adaptador_ok(p):
    return (
        (p / "adapter_config.json").is_file()
        and (p / "adapter_model.safetensors").is_file()
    )

candidatos = [
    Path(
        "/kaggle/working/Piloto_06_SWWC/adapter_final"
    )
]

for arquivo in Path("/kaggle/input").rglob(
    "adapter_config.json"
):
    caminho = str(arquivo).lower()

    if (
        "piloto_06_swwc" in caminho
        or "piloto-06-swwc" in caminho
    ):
        candidatos.append(arquivo.parent)

ADAPTADOR = next(
    (p for p in candidatos if adaptador_ok(p)),
    None
)

# Caso o adaptador esteja em ZIP

if ADAPTADOR is None:

    zips = [
        Path("/kaggle/working/Piloto_06_SWWC.zip")
    ]

    zips += [
        p for p in Path("/kaggle/input").rglob("*.zip")
        if p.name.lower() == "piloto_06_swwc.zip"
    ]

    for zp in zips:

        if not zp.is_file():
            continue

        with zipfile.ZipFile(zp) as z:

            for info in z.infolist():

                partes = Path(info.filename).parts

                if (
                    not info.is_dir()
                    and len(partes) >= 3
                    and partes[:2] == (
                        "Piloto_06_SWWC",
                        "adapter_final"
                    )
                    and ".." not in partes
                ):

                    alvo = Path(
                        "/kaggle/working"
                    ).joinpath(*partes)

                    alvo.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    with z.open(info) as fonte:
                        with alvo.open("wb") as destino:
                            shutil.copyfileobj(
                                fonte, destino
                            )

        p = Path(
            "/kaggle/working/Piloto_06_SWWC/adapter_final"
        )

        if adaptador_ok(p):
            ADAPTADOR = p
            break

if ADAPTADOR is None:
    raise FileNotFoundError(
        "Adaptador P06 nao encontrado. "
        "Adicione Piloto_06_SWWC.zip em Add Input. "
        "Nao repita o treinamento."
    )

# Verificar identidade do adaptador

cfg_adapter = json.loads(
    (ADAPTADOR / "adapter_config.json").read_text(
        encoding="utf-8"
    )
)

assert cfg_adapter.get("peft_type") == "LORA"

assert cfg_adapter.get("base_model_name_or_path") == BASE, (
    "Adaptador de outro modelo-base."
)

metricas = ADAPTADOR.parent / "metricas.json"

if metricas.is_file():

    m = json.loads(
        metricas.read_text(encoding="utf-8")
    )

    assert m.get("sha256_treino") == HASH_TREINO_P06, (
        "Treinamento P06 diferente do esperado."
    )

print("GPU:", torch.cuda.get_device_name(0))
print("Testes SWWC:", len(itens))
print("Adaptador:", ADAPTADOR)
print("Verificacao treino/teste: OK")

# 5. Autenticacao Hugging Face

TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if not TOKEN:
    try:
        TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        pass

assert TOKEN, "Configure HF_TOKEN no Kaggle."

os.environ["HF_TOKEN"] = TOKEN

# 6. Configuracao reproduzivel

SAIDA.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEMENTE)

config = {
    "avaliacao": "exploratoria_legado_P04_SWWC",
    "modelo": BASE,
    "treino_p06_sha256": HASH_TREINO_P06,
    "teste_sha256": sha(TESTE),
    "adaptador_sha256": sha(
        ADAPTADOR / "adapter_model.safetensors"
    ),
    "n_testes": len(itens),
    "ids": [str(x["id"]) for x in itens],
    "system_prompt": SISTEMA,
    "decoding": "greedy",
    "max_new_tokens": MAX_NOVOS_TOKENS,
    "semente": SEMENTE
}

assinatura = hashlib.sha256(
    json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False
    ).encode()
).hexdigest()

config["assinatura"] = assinatura

config_path = SAIDA / "config.json"

if config_path.exists():

    antigo = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    assert antigo == config, (
        "Configuracao anterior diferente."
    )

else:

    config_path.write_text(
        json.dumps(
            config,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

# 7. Liberar modelos anteriores da GPU

for var in (
    "modelo",
    "modelo_base",
    "modelo_p05",
    "modelo_p06",
    "modelo_qlora",
    "p05_model",
    "p06_model",
    "trainer",
    "treinador"
):
    globals().pop(var, None)

gc.collect()
torch.cuda.empty_cache()

# 8. Carregar modelo original

TOKENIZER = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

if TOKENIZER.pad_token is None:
    TOKENIZER.pad_token = TOKENIZER.eos_token

TOKENIZER.padding_side = "left"

eos_ids = [TOKENIZER.eos_token_id]

eot = TOKENIZER.convert_tokens_to_ids("<|eot_id|>")

if (
    isinstance(eot, int)
    and eot >= 0
    and eot not in eos_ids
):
    eos_ids.append(eot)

modelo_base = AutoModelForCausalLM.from_pretrained(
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

modelo_base.eval()

# 9. Funcao de avaliacao

def avaliar(modelo, nome):

    arquivo = SAIDA / f"{nome}.jsonl"

    existentes = (
        ler_jsonl(arquivo)
        if arquivo.exists()
        else []
    )

    assert all(
        x.get("assinatura") == assinatura
        for x in existentes
    ), "Arquivo existente com outra configuracao."

    feitos = {
        str(x["id"]) for x in existentes
    }

    assert len(feitos) == len(existentes), (
        "Predicoes duplicadas."
    )

    print(
        f"\n{nome}: {len(feitos)}/{len(itens)} concluidos"
    )

    for item in tqdm(itens, desc=nome):

        identificador = str(item["id"])

        if identificador in feitos:
            continue

        pergunta = next(
            m["content"]
            for m in reversed(item["messages"])
            if m["role"] == "user"
        )

        mensagens = [
            {
                "role": "system",
                "content": SISTEMA
            },
            {
                "role": "user",
                "content": pergunta
            }
        ]

        prompt = TOKENIZER.apply_chat_template(
            mensagens,
            tokenize=False,
            add_generation_prompt=True
        )

        entrada = TOKENIZER(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
            return_attention_mask=True
        ).to("cuda:0")

        with torch.inference_mode():

            ids = modelo.generate(
                input_ids=entrada["input_ids"],
                attention_mask=entrada["attention_mask"],
                max_new_tokens=MAX_NOVOS_TOKENS,
                do_sample=False,
                num_beams=1,
                eos_token_id=eos_ids,
                pad_token_id=TOKENIZER.eos_token_id
            )

        tokens = ids[
            0,
            entrada["input_ids"].shape[1]:
        ]

        resposta = TOKENIZER.decode(
            tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ).strip()

        n = int(tokens.numel())

        registro = {
            "assinatura": assinatura,
            "id": identificador,
            "tipo": "SWWC",
            "item": str(item.get("item", "")),
            "pergunta": pergunta,
            "modelo": nome,
            "resposta_bruta": resposta,
            "n_tokens_gerados": n,
            "limite_atingido": (
                n >= MAX_NOVOS_TOKENS
                and (
                    n == 0
                    or int(tokens[-1]) not in eos_ids
                )
            ),
            "timestamp_utc": datetime.now(
                timezone.utc
            ).isoformat()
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

    respostas = {
        str(x["id"]): x
        for x in ler_jsonl(arquivo)
    }

    assert len(respostas) == len(itens), (
        "Avaliacao incompleta."
    )

    return respostas

# 10. Baseline — Llama original

assert not isinstance(modelo_base, PeftModel), (
    "O modelo original nao esta limpo."
)

original = avaliar(
    modelo_base,
    "llama_original_swwc"
)

# 11. Aplicar adaptador P06 sem treinamento

modelo_p06 = PeftModel.from_pretrained(
    modelo_base,
    str(ADAPTADOR),
    is_trainable=False
)

modelo_p06.eval()

treinado = avaliar(
    modelo_p06,
    "llama_p06_swwc"
)

# 12. Comparacao

arquivo_csv = SAIDA / "comparacao_bruta.csv"

with arquivo_csv.open(
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(
        f,
        delimiter=";"
    )

    writer.writerow([
        "id",
        "item",
        "pergunta",
        "llama_original",
        "llama_p06"
    ])

    for item in itens:

        identificador = str(item["id"])

        writer.writerow([
            identificador,
            item.get("item", ""),
            original[identificador]["pergunta"],
            original[identificador]["resposta_bruta"],
            treinado[identificador]["resposta_bruta"]
        ])

# 13. Compactar resultados

with zipfile.ZipFile(
    ARQUIVO_ZIP,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    for arquivo in sorted(SAIDA.iterdir()):

        if arquivo.is_file():
            z.write(
                arquivo,
                arcname=arquivo.name
            )

# 14. Resultado final

print("\nPILOTO 06 — AVALIACAO CONCLUIDA")

print("Comparacoes:", len(itens))

print(
    "Respostas distintas — original:",
    len({
        r["resposta_bruta"]
        for r in original.values()
    })
)

print(
    "Respostas distintas — P06:",
    len({
        r["resposta_bruta"]
        for r in treinado.values()
    })
)

print(
    "Sem nota oficial de acerto: "
    "gabaritos T2–T5 ainda pendentes."
)

print("ZIP:", ARQUIVO_ZIP)

display(FileLink(str(ARQUIVO_ZIP)))

# Liberar GPU

del modelo_p06
del modelo_base

gc.collect()
torch.cuda.empty_cache()
