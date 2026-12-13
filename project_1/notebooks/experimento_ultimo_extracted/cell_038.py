# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 38


# ============================================================
# PILOTO 07 — SWPC / XS-BNF v0.1
# TREINAMENTO QLoRA INDEPENDENTE
# Não executa P05, P06 ou P08.
# ============================================================

import os
import re
import sys
import gc
import json
import hashlib
import zipfile
import subprocess
import importlib.util

from pathlib import Path
from collections import Counter

def informar(*args):
    print("[P07]", *args, flush=True)

informar("INICIANDO — procurando arquivos...")

MODELO = "meta-llama/Meta-Llama-3-8B-Instruct"

FONTE_SHA = (
    "7b2176ae90248a9749ec037805c370ff17b47c786cef43c6153cef524aff2c93"
)

PREP_SHA = (
    "2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641"
)

DESTINO = Path(
    "/kaggle/working/XS_BNF_P07_SWPC"
)

ZIP_FINAL = Path(
    "/kaggle/working/XS_BNF_P07_SWPC.zip"
)

SEMENTE = 42

def sha(dados):
    return hashlib.sha256(dados).hexdigest()

def ler_jsonl(dados):
    return [
        json.loads(linha)
        for linha in dados.decode("utf-8").splitlines()
        if linha.strip()
    ]

# ------------------------------------------------------------
# 1. LOCALIZAR ARQUIVOS SEM BUSCA ILIMITADA
# ------------------------------------------------------------

def localizar_arquivos():

    for raiz in (
        "/kaggle/input",
        "/kaggle/working"
    ):

        if not os.path.isdir(raiz):
            continue

        for pasta, subpastas, nomes in os.walk(
            raiz,
            followlinks=False
        ):

            profundidade = len(
                Path(pasta).relative_to(raiz).parts
            )

            if profundidade >= 6:
                subpastas[:] = []

            subpastas[:] = [
                nome
                for nome in subpastas
                if nome not in (
                    ".cache",
                    ".git",
                    "checkpoints",
                    "adapter_final"
                )
            ]

            for nome in nomes:

                original = (
                    nome ==
                    "02_treino_experimental_swpc_swwc.jsonl"
                )

                protocolo = (
                    nome.startswith(
                        "XS_BNF_v01_preparacao"
                    )
                    and nome.endswith(".zip")
                )

                if original or protocolo:
                    yield Path(pasta) / nome

arquivos = list(localizar_arquivos())

informar(
    "Arquivos candidatos encontrados:",
    len(arquivos)
)

fonte = None
preparacao = None

for arquivo in arquivos:

    if arquivo.name == (
        "02_treino_experimental_swpc_swwc.jsonl"
    ):

        if sha(arquivo.read_bytes()) == FONTE_SHA:
            fonte = arquivo

    elif arquivo.name.startswith(
        "XS_BNF_v01_preparacao"
    ):

        try:

            with zipfile.ZipFile(arquivo) as z:

                nome = "prompts_sem_gabarito.jsonl"

                if nome in z.namelist():

                    conteudo = z.read(nome)

                    if sha(conteudo) == PREP_SHA:
                        preparacao = (
                            arquivo,
                            conteudo
                        )

        except zipfile.BadZipFile:
            pass

assert fonte is not None, (
    "Dataset original nao encontrado em Add Input "
    "ou SHA diferente."
)

assert preparacao is not None, (
    "Adicione o ZIP corrigido "
    "XS_BNF_v01_preparacao (1).zip em Add Input."
)

informar("Fonte:", fonte)
informar("Preparacao corrigida:", preparacao[0])

originais = ler_jsonl(
    fonte.read_bytes()
)

testes = ler_jsonl(
    preparacao[1]
)

assert len(testes) == 262

assert Counter(
    x.get("metadata", {}).get("tipo", "GERAL")
    for x in originais
) == {
    "GERAL": 30,
    "SWPC": 24,
    "SWWC": 30
}

assert all(
    "gold_draft" not in x
    and "check" not in x
    for x in testes
)

informar("Arquivos validados.")

# ------------------------------------------------------------
# 2. SEPARAR EXEMPLOS SWPC
# ------------------------------------------------------------

reservados = {
    str(x["item"])
    for x in testes
    if x["tipo"] == "SWPC"
}

componentes = {}
validos = []
exclusoes = []

for exemplo in originais:

    if exemplo.get(
        "metadata", {}
    ).get("tipo") != "SWPC":
        continue

    item = str(
        exemplo["metadata"]["item"]
    )

    resposta = next(
        m["content"]
        for m in exemplo["messages"]
        if m["role"] == "assistant"
    )

    partes = re.split(
        r"\s*SWPC-BNF\s*[:：]\s*",
        resposta,
        maxsplit=1
    )

    assert len(partes) == 2, (
        f"SWPC-BNF ausente: {item}"
    )

    codigo = (
        partes[1]
        .strip()
        .rstrip("。")
        .strip()
    )

    encontrados = re.search(
        r"组成：([^。]+)",
        resposta
    )

    pedacos = (
        encontrados.group(1).split("+")
        if encontrados
        else []
    )

    folhas = re.findall(
        r"(?<![A-Za-z])[A-Z][a-z](?![A-Za-z])",
        codigo
    )

    motivo = None

    if item in reservados:

        motivo = "alvo reservado para teste"

    elif item in {"麦", "磷"}:

        motivo = "anotacao original contestada"

    elif "EL<" in codigo or "TMB/" in codigo:

        motivo = "operador fora da gramatica-alvo"

    elif (
        len(folhas) != len(pedacos)
        or any(
            len(c) != 1
            for c in pedacos
        )
    ):

        motivo = "conversao ambigua de componentes"

    elif any(
        t in componentes
        and componentes[t] != c
        for t, c in zip(folhas, pedacos)
    ):

        motivo = "codigo de componente inconsistente"

    if motivo:

        exclusoes.append({
            "item": item,
            "motivo": motivo
        })

        continue

    for t, c in zip(folhas, pedacos):
        componentes[t] = c

    convertido = re.sub(
        r"(?<![A-Za-z])[A-Z][a-z](?![A-Za-z])",
        lambda m: componentes[m.group()],
        codigo
    )

    assert re.fullmatch(
        r"[\u3400-\u9fffLRBT/‡<>,]+",
        convertido
    ), (item, convertido)

    validos.append({
        "item": item,
        "codigo": convertido,
        "original": codigo
    })

assert len(validos) == 19, (
    f"Esperados 19 itens SWPC, "
    f"encontrados {len(validos)}."
)

assert not (
    reservados
    & {x["item"] for x in validos}
)

informar(
    "Exemplos SWPC validos:",
    len(validos)
)

informar(
    "Exemplos excluidos:",
    len(exclusoes)
)

informar(
    "Distribuicao dos operadores:",
    dict(
        Counter(
            re.match(
                r"[^<]+",
                x["codigo"]
            ).group()
            for x in validos
        )
    )
)

# ------------------------------------------------------------
# 3. CONSTRUIR INSTRUCOES DE TREINAMENTO
# ------------------------------------------------------------

SISTEMA = (
    "You analyze Chinese characters using SWPC-BNF. "
    "Follow the requested output format exactly. "
    "No explanations."
)

registros = []

def acrescentar(
    item,
    tarefa,
    pergunta,
    resposta,
    sistema=SISTEMA
):

    registros.append({
        "messages": [
            {
                "role": "system",
                "content": sistema
            },
            {
                "role": "user",
                "content": pergunta
            },
            {
                "role": "assistant",
                "content": resposta
            }
        ],
        "meta": {
            "item_treino": item,
            "tarefa": tarefa
        }
    })

for exemplo in validos:

    item = exemplo["item"]
    formula = exemplo["codigo"]

    perguntas = [
        (
            f"Analyze Hanzi {item} using SWPC. "
            "Supply one complete assignment "
            "and nothing else."
        ),
        (
            f"For this written character ({item}), "
            "return its spatial decomposition "
            "in SWPC notation."
        ),
        (
            f"请分析汉字「{item}」的字形结构。"
            "只输出汉字和SWPC结构式的等式。"
        ),
        (
            f"Analise o hanzi {item} e produza "
            "somente uma igualdade com sua "
            "estrutura SWPC."
        )
    ]

    for pergunta in perguntas:

        acrescentar(
            item,
            "parse",
            pergunta,
            f"{item} = {formula}"
        )

    acrescentar(
        item,
        "decode",
        (
            "Which character corresponds to this "
            f"SWPC structure: {formula}? "
            "Answer only with the Hanzi."
        ),
        item
    )

    acrescentar(
        item,
        "valid",
        (
            "Judge the structural analysis "
            f"of Hanzi {item}: {formula}. "
            "Return VALID; - if correct."
        ),
        "VALID; -"
    )

    # Construir exemplo negativo por inversao
    # somente quando os filhos sao folhas diferentes.

    m = re.fullmatch(
        r"(LR/|LR‡|TB/|TB‡)<([^<>,]+),([^<>,]+)>",
        formula
    )

    if m and m.group(2) != m.group(3):

        errado = (
            f"{m.group(1)}<"
            f"{m.group(3)},{m.group(2)}>"
        )

        acrescentar(
            item,
            "invalid",
            (
                f"For Hanzi {item}, evaluate "
                f"this incorrect analysis: {errado}. "
                "Reply INVALID; followed by the "
                "corrected SWPC expression."
            ),
            f"INVALID; {formula}"
        )

# Preservar exemplos linguísticos gerais.

for exemplo in originais:

    if exemplo.get(
        "metadata", {}
    ).get("tipo") is None:

        registros.append({
            "messages": exemplo["messages"],
            "meta": {
                "item_treino": "GERAL",
                "tarefa": "linguistico"
            }
        })

assert len(registros) == 159

informar(
    "Instrucoes preparadas:",
    len(registros)
)

# ------------------------------------------------------------
# 4. AUDITORIA PRELIMINAR
# ------------------------------------------------------------

perguntas_teste = {
    x["prompt"].strip()
    for x in testes
    if x["tipo"] == "SWPC"
}

assert not any(
    r["messages"][1]["content"].strip()
    in perguntas_teste
    for r in registros
)

assert not any(
    r["meta"]["item_treino"] in reservados
    for r in registros
)

DESTINO.mkdir(
    parents=True,
    exist_ok=True
)

conteudo_treino = "".join(
    json.dumps(
        x,
        ensure_ascii=False
    ) + "\n"
    for x in registros
).encode("utf-8")

arquivo_treino = (
    DESTINO / "train.jsonl"
)

if arquivo_treino.exists():

    assert (
        arquivo_treino.read_bytes()
        == conteudo_treino
    ), (
        "Dados de treino anteriores diferentes. "
        "Interrompido para preservar reprodutibilidade."
    )

arquivo_treino.write_bytes(
    conteudo_treino
)

relatorio = {
    "piloto": "P07",
    "dominio": "SWPC",
    "protocolo": "XS-BNF v0.1 (draft)",
    "fonte_sha256": FONTE_SHA,
    "preparacao_sha256": PREP_SHA,
    "treino_sha256": sha(conteudo_treino),
    "itens_distintos": len(validos),
    "instrucoes": len(registros),
    "exclusoes": exclusoes,
    "observacoes": [
        "Nenhum gabarito da avaliacao foi usado.",
        "Folhas SWPC convertidas para Hanzi "
        "a partir das anotacoes originais.",
        "Tabela oficial de componentes pendente.",
        "Auditoria integral de familias pendente.",
        "Treinamento exploratorio."
    ]
}

arquivo_auditoria = (
    DESTINO / "auditoria.json"
)

arquivo_auditoria.write_text(
    json.dumps(
        relatorio,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

informar(
    "Dados e auditoria salvos."
)

informar(
    "SHA-256 treinamento:",
    sha(conteudo_treino)
)

# ------------------------------------------------------------
# 5. BIBLIOTECAS
# ------------------------------------------------------------

informar("Verificando bibliotecas...")

for modulo, pacote in (
    ("bitsandbytes", "bitsandbytes==0.49.0"),
    ("peft", "peft")
):

    if importlib.util.find_spec(modulo) is None:

        informar("Instalando:", pacote)

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            pacote
        ])

import torch

from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed
)

from transformers.trainer_utils import (
    get_last_checkpoint
)

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

from kaggle_secrets import UserSecretsClient
from IPython.display import display, FileLink

assert torch.cuda.is_available(), (
    "Ative GPU T4 no Kaggle."
)

informar(
    "GPU:",
    torch.cuda.get_device_name(0)
)

token = (
    os.getenv("HF_TOKEN")
    or os.getenv("HUGGING_FACE_HUB_TOKEN")
)

if not token:

    try:

        token = UserSecretsClient().get_secret(
            "HF_TOKEN"
        )

    except Exception:
        pass

assert token, (
    "HF_TOKEN ausente nos Secrets."
)

# ------------------------------------------------------------
# 6. TOKENIZER E AUDITORIA DE 13 TOKENS
# ------------------------------------------------------------

informar(
    "Carregando tokenizer do Llama 3..."
)

tok = AutoTokenizer.from_pretrained(
    MODELO,
    token=token,
    use_fast=True
)

tok.pad_token = (
    tok.pad_token or tok.eos_token
)

tok.padding_side = "right"

eot_id = tok.convert_tokens_to_ids(
    "<|eot_id|>"
)

assert (
    isinstance(eot_id, int)
    and eot_id >= 0
    and eot_id != tok.unk_token_id
)

def janelas(texto):

    ids = tok(
        texto,
        add_special_tokens=False
    )["input_ids"]

    return {
        tuple(ids[i:i + 13])
        for i in range(len(ids) - 12)
    }

tokens_reservados = set()

for caso in testes:

    if caso["tipo"] == "SWPC":

        tokens_reservados.update(
            janelas(caso["prompt"])
        )

conflitos = [
    r["meta"]
    for r in registros
    if (
        janelas(r["messages"][1]["content"])
        & tokens_reservados
    )
]

relatorio[
    "sobreposicoes_13_tokens_prompt"
] = conflitos

arquivo_auditoria.write_text(
    json.dumps(
        relatorio,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

assert not conflitos, (
    f"Encontradas {len(conflitos)} "
    "sobreposicoes de 13 tokens. "
    "Treinamento bloqueado para auditoria."
)

informar(
    "Auditoria local de prompts: "
    "nenhuma sobreposicao de 13 tokens."
)

# ------------------------------------------------------------
# 7. DATASET TOKENIZADO
# ------------------------------------------------------------

class Dados(Dataset):

    def __init__(self, registros):

        self.data = []

        for registro in registros:

            mensagens = registro["messages"]

            texto_prompt = tok.apply_chat_template(
                mensagens[:-1],
                tokenize=False,
                add_generation_prompt=True
            )

            entrada = tok(
                texto_prompt,
                add_special_tokens=False
            )["input_ids"]

            resposta = tok(
                mensagens[-1]["content"],
                add_special_tokens=False
            )["input_ids"] + [eot_id]

            ids = entrada + resposta

            assert (
                len(ids) <= 512
                and len(resposta) >= 2
            ), (
                f"Exemplo maior que 512: {len(ids)}"
            )

            self.data.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": (
                    [-100] * len(entrada)
                    + resposta
                )
            })

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]

def agrupar(batch):

    maior = max(
        len(x["input_ids"])
        for x in batch
    )

    return {
        chave: torch.tensor(
            [
                x[chave]
                + [pad] * (
                    maior - len(x[chave])
                )
                for x in batch
            ],
            dtype=torch.long
        )

        for chave, pad in (
            ("input_ids", tok.pad_token_id),
            ("attention_mask", 0),
            ("labels", -100)
        )
    }

dados = Dados(registros)

informar(
    "Dataset tokenizado:",
    len(dados),
    "exemplos."
)

# ------------------------------------------------------------
# 8. SALVAMENTO PROGRESSIVO
# ------------------------------------------------------------

def backup_zip():

    temporario = ZIP_FINAL.with_suffix(
        ".zip.tmp"
    )

    with zipfile.ZipFile(
        temporario,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=1
    ) as z:

        for arquivo in DESTINO.rglob("*"):

            if (
                arquivo.is_file()
                and "checkpoints" not in arquivo.parts
            ):

                z.write(
                    arquivo,
                    arcname=str(
                        arquivo.relative_to(
                            DESTINO.parent
                        )
                    )
                )

    os.replace(
        temporario,
        ZIP_FINAL
    )

adaptador = (
    DESTINO / "adapter_final"
)

metricas = (
    DESTINO / "metricas.json"
)

# ------------------------------------------------------------
# 9. TREINAMENTO P07
# ------------------------------------------------------------

if (
    (
        adaptador
        / "adapter_model.safetensors"
    ).exists()
    and metricas.exists()
):

    anteriores = json.loads(
        metricas.read_text(
            encoding="utf-8"
        )
    )

    assert (
        anteriores["treino_sha256"]
        == sha(conteudo_treino)
    )

    informar(
        "P07 ja concluido. "
        "Treinamento nao repetido."
    )

    if not ZIP_FINAL.is_file():
        backup_zip()

else:

    for nome in (
        "modelo",
        "modelo_base",
        "modelo_p05",
        "modelo_p06",
        "trainer"
    ):
        globals().pop(nome, None)

    gc.collect()
    torch.cuda.empty_cache()

    set_seed(SEMENTE)

    informar(
        "Carregando Llama 3 8B em 4 bits..."
    )

    modelo = AutoModelForCausalLM.from_pretrained(
        MODELO,
        token=token,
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

    modelo.config.use_cache = False

    modelo = prepare_model_for_kbit_training(
        modelo,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    modelo = get_peft_model(
        modelo,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj"
            ]
        )
    )

    informar(
        "Modelo carregado."
    )

    informar(
        "Parametros LoRA treinaveis:",
        sum(
            p.numel()
            for p in modelo.parameters()
            if p.requires_grad
        )
    )

    class SalvarEpoca(TrainerCallback):

        def on_save(
            self,
            args,
            state,
            control,
            **kwargs
        ):

            informar(
                "Salvando backup apos a epoca:",
                state.epoch
            )

            kwargs["model"].save_pretrained(
                str(adaptador),
                safe_serialization=True
            )

            tok.save_pretrained(
                str(adaptador)
            )

            backup_zip()

            informar(
                "Backup atualizado:",
                ZIP_FINAL
            )

            return control

    pasta_ckpt = (
        DESTINO / "checkpoints"
    )

    args = TrainingArguments(
        output_dir=str(pasta_ckpt),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        lr_scheduler_type="constant",
        warmup_steps=0,
        optim="paged_adamw_8bit",
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },
        save_strategy="epoch",
        save_total_limit=2,
        logging_steps=5,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        seed=SEMENTE,
        data_seed=SEMENTE
    )

    trainer = Trainer(
        model=modelo,
        args=args,
        train_dataset=dados,
        data_collator=agrupar,
        callbacks=[SalvarEpoca()]
    )

    anterior = (
        get_last_checkpoint(
            str(pasta_ckpt)
        )
        if pasta_ckpt.exists()
        else None
    )

    informar(
        "INICIANDO TREINAMENTO P07 —",
        len(registros),
        "instrucoes, 3 epocas."
    )

    resultado = trainer.train(
        resume_from_checkpoint=anterior
    )

    adaptador.mkdir(
        parents=True,
        exist_ok=True
    )

    modelo.save_pretrained(
        str(adaptador),
        safe_serialization=True
    )

    tok.save_pretrained(
        str(adaptador)
    )

    met = {
        "piloto": "P07",
        "treino_sha256": sha(
            conteudo_treino
        ),
        "epocas": 3,
        "passos": trainer.state.global_step,
        "loss_medio": float(
            resultado.training_loss
        ),
        "historico": trainer.state.log_history
    }

    metricas.write_text(
        json.dumps(
            met,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    backup_zip()

    informar(
        "TREINAMENTO P07 CONCLUIDO."
    )

    del trainer
    del modelo

    gc.collect()
    torch.cuda.empty_cache()

# ------------------------------------------------------------
# 10. RESULTADO FINAL
# ------------------------------------------------------------

assert ZIP_FINAL.is_file(), (
    "ZIP final nao encontrado."
)

informar(
    "ZIP FINAL:",
    ZIP_FINAL
)

display(
    FileLink(str(ZIP_FINAL))
)
