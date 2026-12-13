# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 30


# PILOTO 05 — AVALIAÇÃO COM XGRAMMAR
# Célula única. Não repete treinamento.

import os
import gc
import sys
import json
import csv
import zipfile
import hashlib
import subprocess
import importlib.util
from pathlib import Path

import torch
from tqdm.auto import tqdm
from kaggle_secrets import UserSecretsClient

# Dependências
for modulo, pacote in [
    ("bitsandbytes", "bitsandbytes==0.49.0"),
    ("peft", "peft"),
    ("xgrammar", "xgrammar==0.2.9")
]:
    if importlib.util.find_spec(modulo) is None:
        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", pacote
        ])

import xgrammar as xgr
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from transformers.utils import is_bitsandbytes_available
from peft import PeftModel

# Configurações
BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

FONTE = Path(
    "/kaggle/input/datasets/gabrielgasg/"
    "llama3-piloto04-swpc-swwc"
)

TESTE = FONTE / "03_teste_estrutural_perguntas.jsonl"

SAIDA = Path(
    "/kaggle/working/Avaliacao_P05_SWPC_XGrammar"
)

ZIP = Path(
    "/kaggle/working/Avaliacao_P05_SWPC_com_XGrammar.zip"
)

TOKEN_LIMIT = 512

SISTEMA = (
    "Siga exatamente o formato solicitado na pergunta. "
    "Quando for exigida uma expressão SWPC-BNF, "
    "preserve seus operadores, símbolos e parênteses "
    "estruturais. Não acrescente exemplos."
)

SHA_TESTE = (
    "09f3b2d2ddeab5e16e688bc7b9e0015a8f7108e6f65981986464f152e181ec26"
)

SHA_ADAPTER = (
    "10dba82b14d615ddb9b2257a3ae7eecbac81855b069cec1399436104c6d05d5b"
)

assert torch.cuda.is_available(), "Ative GPU T4."
assert is_bitsandbytes_available(), (
    "bitsandbytes não reconhecido. Reinicie a sessão."
)
assert TESTE.is_file(), "Dataset de testes não encontrado."

SAIDA.mkdir(parents=True, exist_ok=True)

def ler(path):
    with path.open(encoding="utf-8") as f:
        return [
            json.loads(linha)
            for linha in f
            if linha.strip()
        ]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

# Testes SWPC
itens = [
    x for x in ler(TESTE)
    if x.get("tipo") == "SWPC"
]

assert len(itens) == 12
assert len({str(x["id"]) for x in itens}) == 12
assert sha(TESTE) == SHA_TESTE, (
    "Arquivo de testes diferente da avaliação anterior."
)

# Localizar adaptador do Piloto 05
candidatos = [
    Path("/kaggle/working/Piloto_05_SWPC/adapter_final")
]

candidatos += [
    p.parent
    for p in Path("/kaggle/input").rglob("adapter_config.json")
    if (
        "piloto_05" in str(p).lower()
        or "piloto-05" in str(p).lower()
    )
]

adaptador = next(
    (
        p for p in candidatos
        if (p / "adapter_config.json").is_file()
        and (p / "adapter_model.safetensors").is_file()
        and sha(p / "adapter_model.safetensors") == SHA_ADAPTER
    ),
    None
)

assert adaptador is not None, (
    "Adaptador P05 não encontrado. "
    "Adicione-o em Add Input. Não repita treinamento."
)

print("GPU:", torch.cuda.get_device_name(0))
print("Testes SWPC:", len(itens))
print("Adaptador:", adaptador)

# Token Hugging Face
TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if not TOKEN:
    TOKEN = UserSecretsClient().get_secret("HF_TOKEN")

assert TOKEN, "Configure HF_TOKEN no Kaggle."

# Gramática estrutural SWPC
# Não inclui gabaritos de caracteres testados.

GRAMATICA = r"""
root ::= op "<" a4 "," a4 ">"
a4 ::= folha | n4
n4 ::= op "<" a3 "," a3 ">"
a3 ::= folha | n3
n3 ::= op "<" a2 "," a2 ">"
a2 ::= folha | n2
n2 ::= op "<" a1 "," a1 ">"
a1 ::= folha | n1
n1 ::= op "<" folha "," folha ">"
op ::= "LR/" | "LR‡" | "TB/" | "TB‡"
folha ::= [A-Za-z] [A-Za-z] | [\u3400-\u9fff] | [\u2e80-\u2eff] | [\u2f00-\u2fdf] | [\uf900-\ufaff]
""".strip()

tokenizer_xg = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

tokenizer_xg.pad_token = (
    tokenizer_xg.pad_token or tokenizer_xg.eos_token
)
tokenizer_xg.padding_side = "left"

info_xg = xgr.TokenizerInfo.from_huggingface(
    tokenizer_xg,
    vocab_size=AutoConfig.from_pretrained(
        BASE, token=TOKEN
    ).vocab_size
)

gramatica_compilada = xgr.GrammarCompiler(
    info_xg
).compile_grammar(GRAMATICA)

print("XGrammar compilado com sucesso.")

# Identificação da execução
config = {
    "modelo": BASE,
    "sha_teste": SHA_TESTE,
    "sha_adapter": SHA_ADAPTER,
    "sha_gramatica": hashlib.sha256(
        GRAMATICA.encode()
    ).hexdigest(),
    "limite": TOKEN_LIMIT,
    "prompt": SISTEMA,
    "decodificacao": "greedy",
    "tipo": "SWPC",
    "avaliacao": "exploratoria"
}

assinatura = hashlib.sha256(
    json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False
    ).encode()
).hexdigest()

config["assinatura"] = assinatura

arquivo_config = SAIDA / "config.json"

if arquivo_config.exists():
    anterior = json.loads(
        arquivo_config.read_text(encoding="utf-8")
    )
    assert anterior.get("assinatura") == assinatura, (
        "Configuração anterior diferente."
    )

arquivo_config.write_text(
    json.dumps(config, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

(SAIDA / "swpc.ebnf").write_text(
    GRAMATICA,
    encoding="utf-8"
)

# Limpar modelos antigos da memória
for variavel in [
    "modelo",
    "modelo_base",
    "modelo_p05",
    "modelo_qlora",
    "p05_model",
    "p06_model"
]:
    globals().pop(variavel, None)

gc.collect()
torch.cuda.empty_cache()

# Carregar Llama original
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
    attn_implementation="eager",
    low_cpu_mem_usage=True
)

modelo_base.eval()

eos_ids = [tokenizer_xg.eos_token_id]
eot = tokenizer_xg.convert_tokens_to_ids("<|eot_id|>")

if (
    isinstance(eot, int)
    and eot >= 0
    and eot not in eos_ids
):
    eos_ids.append(eot)

# Função de avaliação
def avaliar(modelo, nome):

    arquivo = SAIDA / (nome + ".jsonl")

    anteriores = ler(arquivo) if arquivo.exists() else []

    assert all(
        x.get("assinatura") == assinatura
        for x in anteriores
    ), "Resultados anteriores incompatíveis."

    feitos = {x["id"] for x in anteriores}

    assert len(feitos) == len(anteriores), (
        "Há respostas duplicadas."
    )

    print(f"{nome}: {len(feitos)}/12 concluídas")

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
            {"role": "system", "content": SISTEMA},
            {"role": "user", "content": pergunta}
        ]

        prompt = tokenizer_xg.apply_chat_template(
            mensagens,
            tokenize=False,
            add_generation_prompt=True
        )

        entrada = tokenizer_xg(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
            return_attention_mask=True
        ).to("cuda:0")

        # Novo processador para cada resposta
        processador = XGrammarProcessor(
            gramatica_compilada
        )

        with torch.inference_mode():

            resultado = modelo.generate(
                input_ids=entrada["input_ids"],
                attention_mask=entrada["attention_mask"],
                max_new_tokens=TOKEN_LIMIT,
                do_sample=False,
                num_beams=1,
                logits_processor=[processador],
                eos_token_id=eos_ids,
                pad_token_id=tokenizer_xg.eos_token_id
            )

        gerado = resultado[
            0, entrada["input_ids"].shape[1]:
        ]

        resposta = tokenizer_xg.decode(
            gerado,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        ).strip()

        n_tokens = int(gerado.numel())

        registro = {
            "assinatura": assinatura,
            "id": identificador,
            "item": str(item["item"]),
            "pergunta": pergunta,
            "modelo": nome,
            "resposta": resposta,
            "n_tokens": n_tokens,
            "limite_atingido": (
                n_tokens >= TOKEN_LIMIT
                and int(gerado[-1]) not in eos_ids
            )
        }

        with arquivo.open(
            "a", encoding="utf-8"
        ) as f:
            f.write(
                json.dumps(
                    registro,
                    ensure_ascii=False
                ) + "\n"
            )

    dados = {
        x["id"]: x
        for x in ler(arquivo)
    }

    assert len(dados) == 12, (
        "Avaliação incompleta."
    )

    return dados

# Avaliação 1 — Llama original com XGrammar
print("\nAVALIANDO LLAMA ORIGINAL + XGRAMMAR")

original = avaliar(
    modelo_base,
    "original_xgrammar"
)

# Avaliação 2 — Piloto 05 com XGrammar
print("\nCARREGANDO ADAPTADOR SWPC")

modelo_p05 = PeftModel.from_pretrained(
    modelo_base,
    str(adaptador),
    is_trainable=False
)

modelo_p05.eval()

print("\nAVALIANDO PILOTO 05 + XGRAMMAR")

treinado = avaliar(
    modelo_p05,
    "p05_xgrammar"
)

# Comparação
arquivo_csv = SAIDA / "comparacao.csv"

with arquivo_csv.open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    writer = csv.writer(f, delimiter=";")

    writer.writerow([
        "id",
        "caractere",
        "original_xgrammar",
        "p05_xgrammar"
    ])

    for item in itens:

        identificador = str(item["id"])

        writer.writerow([
            identificador,
            item["item"],
            original[identificador]["resposta"],
            treinado[identificador]["resposta"]
        ])

# Compactação
with zipfile.ZipFile(
    ZIP,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    for arquivo in sorted(SAIDA.iterdir()):

        if arquivo.is_file():
            z.write(
                arquivo,
                arcname=arquivo.name
            )

print("\nAVALIAÇÃO CONCLUÍDA")
print("ZIP:", ZIP)

print(
    "Respostas distintas — original:",
    len({x["resposta"] for x in original.values()})
)

print(
    "Respostas distintas — Piloto 05:",
    len({x["resposta"] for x in treinado.values()})
)
