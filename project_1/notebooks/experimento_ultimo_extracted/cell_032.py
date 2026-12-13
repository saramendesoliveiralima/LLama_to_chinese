# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 32


# ============================================================
# PILOTO 06 — SWWC COM XGRAMMAR
# Llama original + XGrammar
# Llama P06 QLoRA + XGrammar
# NÃO EXECUTA TREINAMENTO
# ============================================================

import os
import sys
import gc
import json
import csv
import hashlib
import zipfile
import subprocess
import importlib.util
from pathlib import Path

# 1. DEPENDENCIAS

for modulo, pacote in (
    ("bitsandbytes", "bitsandbytes==0.49.0"),
    ("peft", "peft"),
    ("xgrammar", "xgrammar==0.2.9")
):
    if importlib.util.find_spec(modulo) is None:
        subprocess.check_call([
            sys.executable, "-m", "pip",
            "install", "-q", pacote
        ])

import torch
import xgrammar as xgr

from tqdm.auto import tqdm
from kaggle_secrets import UserSecretsClient

from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from transformers.utils import is_bitsandbytes_available
from peft import PeftModel
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
from IPython.display import display, FileLink

# 2. CONFIGURACOES

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

TESTE = Path(
    "/kaggle/input/datasets/gabrielgasg/"
    "llama3-piloto04-swpc-swwc/"
    "03_teste_estrutural_perguntas.jsonl"
)

PASTA = Path(
    "/kaggle/working/Avaliacao_P06_SWWC_XGrammar"
)

ARQUIVO_ZIP = Path(
    "/kaggle/working/Avaliacao_P06_SWWC_com_XGrammar.zip"
)

SHA_TESTE = (
    "09f3b2d2ddeab5e16e688bc7b9e0015"
    "a8f7108e6f65981986464f152e181ec26"
)

SHA_P06 = (
    "e90753f60250bfef172679fe391556f2"
    "d100345706c9b4aae2185005d1a789b9"
)

LIMITE = 512

# Mesmo prompt da avaliacao P06 sem XGrammar.
SISTEMA = (
    "Siga exatamente o formato solicitado na pergunta. "
    "Quando for exigida uma expressao SWWC-BNF, "
    "preserve os operadores, simbolos e parenteses "
    "estruturais. Nao acrescente exemplos."
)

assert torch.cuda.is_available(), "Ative GPU T4 no Kaggle."

assert is_bitsandbytes_available(), (
    "bitsandbytes nao reconhecido. Reinicie a sessao Python."
)

assert TESTE.is_file(), (
    "Dataset llama3-piloto04-swpc-swwc nao encontrado."
)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def ler_jsonl(p):
    with p.open(encoding="utf-8") as f:
        return [
            json.loads(linha)
            for linha in f
            if linha.strip()
        ]

# 3. VALIDACAO DOS TESTES

assert sha(TESTE) == SHA_TESTE, (
    "Arquivo de testes diferente da avaliacao anterior."
)

itens = [
    x for x in ler_jsonl(TESTE)
    if x.get("tipo") == "SWWC"
]

assert len(itens) == 18

assert len({
    str(x["id"]) for x in itens
}) == 18

# 4. LOCALIZAR ADAPTADOR P06

candidatos = [
    Path(
        "/kaggle/working/Piloto_06_SWWC/adapter_final"
    )
]

candidatos += [
    p.parent
    for p in Path("/kaggle/input").rglob(
        "adapter_config.json"
    )
]

adaptador = next(
    (
        p for p in candidatos
        if (p / "adapter_config.json").is_file()
        and (p / "adapter_model.safetensors").is_file()
        and sha(
            p / "adapter_model.safetensors"
        ) == SHA_P06
    ),
    None
)

assert adaptador is not None, (
    "Adaptador P06 nao encontrado. "
    "Adicione o dataset Piloto_06_SWWC em Add Input. "
    "Nao repita o treinamento."
)

# 5. TOKEN HUGGING FACE

TOKEN = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if not TOKEN:
    TOKEN = UserSecretsClient().get_secret("HF_TOKEN")

assert TOKEN, "Configure HF_TOKEN nos Secrets do Kaggle."

# 6. GRAMATICA SWWC
#
# Operadores conforme exemplos do protocolo XS-BNF.
# Profundidade limitada a cinco niveis.
# Nao fornece respostas corretas dos testes.
#
# LEX permanece permitido, mas sua interpretacao
# oficial ainda depende de confirmacao do professor.

GRAMATICA = r'''
root ::= expr5 | "LEX"
expr5 ::= op "<" arg4 "," arg4 ">" | "PRA/<" expr4 ">"
arg4 ::= folha | expr4
expr4 ::= op "<" arg3 "," arg3 ">" | "PRA/<" expr3 ">"
arg3 ::= folha | expr3
expr3 ::= op "<" arg2 "," arg2 ">" | "PRA/<" expr2 ">"
arg2 ::= folha | expr2
expr2 ::= op "<" arg1 "," arg1 ">" | "PRA/<" expr1 ">"
arg1 ::= folha | expr1
expr1 ::= op "<" folha "," folha ">"
op ::= "VO/" | "RC/" | "MH/" | "CO-ANT/" | "CO-SYN/" | "PRE/" | "SUF/" | "RED2/" | "TRY/" | "REP/" | "CO/"
folha ::= [\u3400-\u9fff]
'''.strip()

# 7. TOKENIZER E COMPILACAO XGRAMMAR

PASTA.mkdir(
    parents=True,
    exist_ok=True
)

TOKENIZER = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

if TOKENIZER.pad_token is None:
    TOKENIZER.pad_token = TOKENIZER.eos_token

TOKENIZER.padding_side = "left"

info = xgr.TokenizerInfo.from_huggingface(
    TOKENIZER,
    vocab_size=AutoConfig.from_pretrained(
        BASE,
        token=TOKEN
    ).vocab_size
)

gramatica_compilada = xgr.GrammarCompiler(
    info
).compile_grammar(GRAMATICA)

print("GPU:", torch.cuda.get_device_name(0))
print("SWWC: 18 testes encontrados.")
print("Adaptador P06:", adaptador)
print("XGrammar: gramática compilada com sucesso.")

# 8. REGISTRO REPRODUZIVEL

config = {
    "experimento": "P06_SWWC_com_XGrammar_exploratorio",
    "modelo": BASE,
    "sha_teste": SHA_TESTE,
    "sha_adapter": SHA_P06,
    "sha_gramatica": hashlib.sha256(
        GRAMATICA.encode()
    ).hexdigest(),
    "sistema": SISTEMA,
    "decodificacao": "greedy",
    "max_new_tokens": LIMITE,
    "n_itens": len(itens),
    "protocolo": "XS-BNF v0.1 draft; conjunto legado P04"
}

assinatura = hashlib.sha256(
    json.dumps(
        config,
        sort_keys=True,
        ensure_ascii=False
    ).encode()
).hexdigest()

config["assinatura"] = assinatura

arquivo_config = PASTA / "config.json"

if arquivo_config.exists():
    assert json.loads(
        arquivo_config.read_text(encoding="utf-8")
    ) == config, (
        "Configuracao anterior diferente nesta pasta."
    )

arquivo_config.write_text(
    json.dumps(
        config,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(PASTA / "swwc.ebnf").write_text(
    GRAMATICA,
    encoding="utf-8"
)

# 9. LIBERAR GPU

for variavel in (
    "modelo",
    "modelo_base",
    "modelo_p05",
    "modelo_p06",
    "modelo_qlora",
    "p05_model",
    "p06_model"
):
    globals().pop(variavel, None)

gc.collect()
torch.cuda.empty_cache()

# 10. CARREGAR LLAMA ORIGINAL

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

eos_ids = [TOKENIZER.eos_token_id]

eot_id = TOKENIZER.convert_tokens_to_ids(
    "<|eot_id|>"
)

if (
    isinstance(eot_id, int)
    and eot_id >= 0
    and eot_id not in eos_ids
):
    eos_ids.append(eot_id)

# 11. FUNCAO DE AVALIACAO

def avaliar(modelo, nome):

    arquivo = PASTA / (nome + ".jsonl")

    anteriores = (
        ler_jsonl(arquivo)
        if arquivo.exists()
        else []
    )

    assert all(
        x.get("assinatura") == assinatura
        for x in anteriores
    ), "Resultados anteriores incompatíveis."

    feitos = {
        str(x["id"])
        for x in anteriores
    }

    assert len(feitos) == len(anteriores), (
        "Existem respostas duplicadas."
    )

    print(
        f"{nome}: {len(feitos)}/18 concluidos"
    )

    for item in tqdm(itens, desc=nome):

        id_item = str(item["id"])

        if id_item in feitos:
            continue

        pergunta = next(
            m["content"]
            for m in reversed(item["messages"])
            if m["role"] == "user"
        )

        conversa = [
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
            conversa,
            tokenize=False,
            add_generation_prompt=True
        )

        entrada = TOKENIZER(
            prompt,
            add_special_tokens=False,
            return_tensors="pt",
            return_attention_mask=True
        ).to("cuda:0")

        # Processador novo para cada pergunta.
        processador = XGrammarProcessor(
            gramatica_compilada
        )

        with torch.inference_mode():

            ids = modelo.generate(
                input_ids=entrada["input_ids"],
                attention_mask=entrada["attention_mask"],
                max_new_tokens=LIMITE,
                do_sample=False,
                num_beams=1,
                logits_processor=[processador],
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
            "id": id_item,
            "item": str(item["item"]),
            "pergunta": pergunta,
            "modelo": nome,
            "resposta": resposta,
            "n_tokens": n,
            "limite_atingido": (
                n >= LIMITE
                and (
                    n == 0
                    or int(tokens[-1]) not in eos_ids
                )
            )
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

    resultado = {
        str(x["id"]): x
        for x in ler_jsonl(arquivo)
    }

    assert len(resultado) == 18, (
        "A avaliacao terminou incompleta."
    )

    return resultado

# 12. AVALIAR LLAMA ORIGINAL + XGRAMMAR

print("\nAVALIANDO LLAMA ORIGINAL + XGRAMMAR")

original = avaliar(
    modelo_base,
    "original_xgrammar"
)

# 13. AVALIAR PILOTO 06 + XGRAMMAR

print("\nCARREGANDO ADAPTADOR SWWC")

modelo_p06 = PeftModel.from_pretrained(
    modelo_base,
    str(adaptador),
    is_trainable=False
)

modelo_p06.eval()

print("\nAVALIANDO PILOTO 06 + XGRAMMAR")

treinado = avaliar(
    modelo_p06,
    "p06_xgrammar"
)

# 14. COMPARACAO

with (PASTA / "comparacao.csv").open(
    "w",
    encoding="utf-8-sig",
    newline=""
) as f:

    w = csv.writer(
        f,
        delimiter=";"
    )

    w.writerow([
        "id",
        "palavra",
        "original_xgrammar",
        "p06_xgrammar"
    ])

    for item in itens:

        id_item = str(item["id"])

        w.writerow([
            id_item,
            item["item"],
            original[id_item]["resposta"],
            treinado[id_item]["resposta"]
        ])

# 15. GERAR ZIP

with zipfile.ZipFile(
    ARQUIVO_ZIP,
    "w",
    zipfile.ZIP_DEFLATED
) as z:

    for arquivo in sorted(PASTA.iterdir()):

        if arquivo.is_file():
            z.write(
                arquivo,
                arcname=arquivo.name
            )

# 16. RESULTADO FINAL

print("\nAVALIACAO P06 COM XGRAMMAR CONCLUIDA")

print("18 respostas originais + 18 respostas P06")

print(
    "Respostas distintas — original:",
    len({
        x["resposta"]
        for x in original.values()
    })
)

print(
    "Respostas distintas — P06:",
    len({
        x["resposta"]
        for x in treinado.values()
    })
)

print("\nZIP:", ARQUIVO_ZIP)

display(FileLink(str(ARQUIVO_ZIP)))

# Liberar GPU sem apagar os resultados.
del modelo_p06
del modelo_base

gc.collect()
torch.cuda.empty_cache()
