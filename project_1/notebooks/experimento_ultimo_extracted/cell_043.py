# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 43


# ============================================================
# P10 — SWPC-BNF / LLAMA 3 8B / QLoRA
# 1000 caracteres distintos / 2000 instrucoes
# 100 caracteres de validacao / 200 instrucoes
# 2 epocas / 500 passos
#
# Requer o MESMO dataset ja utilizado pelo P09:
# XS_BNF_P09_P10_dados_auditados
#
# GPU: Tesla T4
# Secret: HF_TOKEN
# XGrammar sera aplicado posteriormente, na avaliacao.
# ============================================================

import os
import sys
import gc
import json
import zipfile
import hashlib
import subprocess
import importlib.util
import inspect

from pathlib import Path
from collections import Counter


def info(*xs):
    print("[P10 SWPC]", *xs, flush=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def records(data):
    return [
        json.loads(line)
        for line in data.decode("utf-8").splitlines()
        if line.strip()
    ]


# ------------------------------------------------------------
# 1. CONFIGURACAO
# ------------------------------------------------------------

NAME = "XS_BNF_P10_SWPC"

BASE = "meta-llama/Meta-Llama-3-8B-Instruct"

TRAIN_HASH = (
    "baaaf4b069c5f3402b98d32089ebbef8a2c0d6aa9272d793c810ffee601d9216"
)

VAL_HASH = (
    "a77b6a43eb45001006e7c2c9e49a25e43de57a4de9827ce2ef5e82a274a3ece6"
)

OUT = Path("/kaggle/working") / NAME

ARCHIVE = Path("/kaggle/working") / (NAME + ".zip")

SEED = 20261204

NOTE = "LEIA_PRIMEIRO.md"

info("Localizando conjunto SWPC auditado...")


# ------------------------------------------------------------
# 2. LOCALIZAR OS ARQUIVOS NO KAGGLE
# ------------------------------------------------------------

trainbytes = None
valbytes = None
mb = None
noteb = None
where = None

for root in ("/kaggle/input", "/kaggle/working"):

    if not os.path.isdir(root):
        continue

    for parent, folders, files in os.walk(
        root,
        followlinks=False
    ):

        depth = len(Path(parent).relative_to(root).parts)

        if depth >= 6:
            folders[:] = []

        folders[:] = [
            x for x in folders
            if x not in (
                ".cache",
                "checkpoints",
                "adapter_final"
            )
        ]

        if trainbytes is not None:
            break

        for filename in files:

            p = Path(parent) / filename

            # Caso o ZIP esteja montado sem extracao

            if filename.endswith(".zip") and "P09_P10" in filename:

                try:

                    with zipfile.ZipFile(p) as z:

                        if "SWPC/train_instrucoes.jsonl" not in z.namelist():
                            continue

                        t = z.read("SWPC/train_instrucoes.jsonl")
                        v = z.read("SWPC/val_instrucoes.jsonl")

                        if digest(t) != TRAIN_HASH:
                            continue

                        if digest(v) != VAL_HASH:
                            continue

                        trainbytes = t
                        valbytes = v

                        mb = z.read("manifesto.json")
                        noteb = z.read(NOTE)

                        where = str(p)
                        break

                except (
                    OSError,
                    zipfile.BadZipFile,
                    KeyError
                ):
                    pass

            # Caso o Kaggle ja tenha extraido o dataset

            elif (
                filename == "train_instrucoes.jsonl"
                and Path(parent).name == "SWPC"
            ):

                vpath = Path(parent) / "val_instrucoes.jsonl"

                mpath = Path(parent).parent / "manifesto.json"

                npath = Path(parent).parent / NOTE

                if not (
                    vpath.is_file()
                    and mpath.is_file()
                    and npath.is_file()
                ):
                    continue

                t = p.read_bytes()
                v = vpath.read_bytes()

                if digest(t) != TRAIN_HASH:
                    continue

                if digest(v) != VAL_HASH:
                    continue

                trainbytes = t
                valbytes = v

                mb = mpath.read_bytes()
                noteb = npath.read_bytes()

                where = str(Path(parent).parent)
                break

    if trainbytes is not None:
        break


assert trainbytes is not None, (
    "Dataset SWPC auditado nao encontrado. "
    "Verifique se xs-bnf-p09-p10-dados-auditados "
    "esta vinculado ao notebook em Add Input."
)

manifest = json.loads(mb)

tr = records(trainbytes)
va = records(valbytes)


# ------------------------------------------------------------
# 3. AUDITORIA DO CORPUS
# ------------------------------------------------------------

assert len(tr) == 2000
assert len(va) == 200

train_items = {x["item"] for x in tr}
val_items = {x["item"] for x in va}

assert len(train_items) == 1000
assert len(val_items) == 100

assert not (
    train_items & val_items
), "Vazamento entre treino e validacao."

assert manifest["domains"]["SWPC"]["train_items"] == 1000

assert manifest["domains"]["SWPC"]["leakage_draft_exact"] == 0


info("Dados encontrados em:", where)

info("Treino: 1000 caracteres / 2000 instrucoes")

info("Validacao: 100 caracteres / 200 instrucoes")

info("Sobreposicao exata com testes draft: 0")

info(
    "Operadores no treino:",
    Counter(x["operator"] for x in tr)
)

info(
    "Tarefas no treino:",
    Counter(x["task"] for x in tr)
)


OUT.mkdir(
    parents=True,
    exist_ok=True
)

(OUT / "manifesto_original.json").write_bytes(mb)

(OUT / "auditoria_dados.md").write_bytes(noteb)

(OUT / "treino_sha256.txt").write_text(
    digest(trainbytes) + "\n"
)

(OUT / "val_sha256.txt").write_text(
    digest(valbytes) + "\n"
)


# ------------------------------------------------------------
# 4. DEPENDENCIAS
# ------------------------------------------------------------

for module, package in [
    ("bitsandbytes", "bitsandbytes"),
    ("peft", "peft"),
    ("accelerate", "accelerate")
]:

    if importlib.util.find_spec(module) is None:

        info("Instalando:", package)

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            package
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

from transformers.trainer_utils import get_last_checkpoint

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

from IPython.display import display, FileLink


assert torch.cuda.is_available(), (
    "Ative a GPU Tesla T4 no Kaggle."
)

info("GPU:", torch.cuda.get_device_name(0))


# ------------------------------------------------------------
# 5. AUTENTICACAO HUGGING FACE
# ------------------------------------------------------------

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

assert TOKEN, (
    "Configure o segredo HF_TOKEN no Kaggle."
)

set_seed(SEED)


# ------------------------------------------------------------
# 6. TOKENIZADOR
# ------------------------------------------------------------

tok = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

tok.pad_token = tok.pad_token or tok.eos_token

tok.padding_side = "right"

eot = tok.convert_tokens_to_ids("<|eot_id|>")

assert (
    isinstance(eot, int)
    and eot >= 0
    and eot != tok.unk_token_id
)


SYSTEM = (
    "Analyze Chinese character composition using "
    "the SWPC-BNF expressions and operator labels "
    "specified in the task. "
    "Follow exactly the requested output format; "
    "do not explain your answer."
)


# ------------------------------------------------------------
# 7. PREPARAR INSTRUCOES
# ------------------------------------------------------------

class Corp(Dataset):

    def __init__(self, raw):

        self.items = []

        for j, row in enumerate(raw):

            context = [
                {
                    "role": "system",
                    "content": SYSTEM
                },
                {
                    "role": "user",
                    "content": row["prompt"]
                }
            ]

            header = tok.apply_chat_template(
                context,
                tokenize=False,
                add_generation_prompt=True
            )

            ids_header = tok(
                header,
                add_special_tokens=False
            )["input_ids"]

            ids_answer = tok(
                row["response"],
                add_special_tokens=False
            )["input_ids"] + [eot]

            ids = ids_header + ids_answer

            assert (
                2 <= len(ids_answer)
                and len(ids) <= 512
            ), (
                j,
                len(ids),
                row["item"]
            )

            self.items.append({
                "input_ids": ids,
                "attention_mask": [1] * len(ids),
                "labels": (
                    [-100] * len(ids_header)
                    + ids_answer
                )
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def pad(batch):

    size = max(
        len(row["input_ids"])
        for row in batch
    )

    return {
        key: torch.tensor(
            [
                row[key]
                + [value] * (size - len(row[key]))
                for row in batch
            ],
            dtype=torch.long
        )
        for key, value in [
            ("input_ids", tok.pad_token_id),
            ("attention_mask", 0),
            ("labels", -100)
        ]
    }


trainset = Corp(tr)
valset = Corp(va)

info(
    "Tokenizacao concluida:",
    len(trainset),
    "treino;",
    len(valset),
    "validacao"
)


# ------------------------------------------------------------
# 8. BACKUP E RECUPERACAO
# ------------------------------------------------------------

adir = OUT / "adapter_final"

metpath = OUT / "metricas.json"

ckp = OUT / "checkpoints"


def pack_archive():

    tmp = Path(str(ARCHIVE) + ".tmp")

    with zipfile.ZipFile(
        tmp,
        "w",
        zipfile.ZIP_DEFLATED,
        compresslevel=1
    ) as z:

        for p in sorted(OUT.rglob("*")):

            if (
                p.is_file()
                and "checkpoints" not in p.parts
            ):

                z.write(
                    p,
                    p.relative_to(OUT.parent)
                )

    os.replace(tmp, ARCHIVE)


# ------------------------------------------------------------
# 9. VERIFICAR SE O P10 JA TERMINOU
# ------------------------------------------------------------

if (
    (adir / "adapter_model.safetensors").exists()
    and metpath.exists()
):

    previous = json.loads(metpath.read_text())

    assert previous["train_sha256"] == TRAIN_HASH, (
        "O adaptador existente pertence a outro corpus."
    )

    info("P10 ja concluido. Nao repetir treinamento.")

    if not ARCHIVE.exists():
        pack_archive()


else:

    # --------------------------------------------------------
    # 10. CARREGAMENTO DO LLAMA ORIGINAL
    # --------------------------------------------------------

    gc.collect()
    torch.cuda.empty_cache()

    info("Carregando Llama 3 8B original em 4 bits...")

    model_kwargs = {
        "token": TOKEN,
        "device_map": {"": 0},
        "quantization_config": BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        ),
        "attn_implementation": "eager",
        "low_cpu_mem_usage": True
    }

    dtype_key = (
        "dtype"
        if "dtype" in inspect.signature(
            AutoModelForCausalLM.from_pretrained
        ).parameters
        else "torch_dtype"
    )

    model_kwargs[dtype_key] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        **model_kwargs
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            "use_reentrant": False
        }
    )

    model = get_peft_model(
        model,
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
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj"
            ]
        )
    )

    trainable = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    info("Parametros LoRA treinaveis:", trainable)


    # --------------------------------------------------------
    # 11. BACKUP AUTOMATICO AO FINAL DE CADA EPOCA
    # --------------------------------------------------------

    class SavePerEpoch(TrainerCallback):

        def on_save(
            self,
            args,
            state,
            control,
            **kwargs
        ):

            info("Backup ao final da epoca", state.epoch)

            kwargs["model"].save_pretrained(
                str(adir),
                safe_serialization=True
            )

            tok.save_pretrained(str(adir))

            (OUT / "progresso.json").write_text(
                json.dumps(
                    {
                        "global_step": state.global_step,
                        "epoch": state.epoch,
                        "history": state.log_history
                    },
                    ensure_ascii=False,
                    indent=2
                )
            )

            pack_archive()

            info("Backup ZIP:", ARCHIVE)

            return control


    # --------------------------------------------------------
    # 12. CONFIGURACAO DO TREINAMENTO
    # --------------------------------------------------------

    kw = dict(
        output_dir=str(ckp),

        num_train_epochs=2,

        per_device_train_batch_size=1,

        per_device_eval_batch_size=1,

        gradient_accumulation_steps=8,

        learning_rate=5e-5,

        lr_scheduler_type="cosine",

        # Compatibilidade com a versao do Kaggle:
        # warmup_ratio foi substituido por warmup_steps.
        warmup_steps=15,

        optim="paged_adamw_8bit",

        fp16=True,

        bf16=False,

        gradient_checkpointing=True,

        gradient_checkpointing_kwargs={
            "use_reentrant": False
        },

        save_strategy="epoch",

        save_total_limit=2,

        load_best_model_at_end=True,

        metric_for_best_model="eval_loss",

        greater_is_better=False,

        logging_steps=20,

        logging_first_step=True,

        report_to="none",

        remove_unused_columns=False,

        dataloader_pin_memory=False,

        seed=SEED,

        data_seed=SEED,

        max_grad_norm=0.3
    )

    signature = inspect.signature(TrainingArguments).parameters

    eval_key = (
        "eval_strategy"
        if "eval_strategy" in signature
        else "evaluation_strategy"
    )

    kw[eval_key] = "epoch"

    incompatible = sorted(set(kw) - set(signature))

    assert not incompatible, (
        "Parametros incompatíveis: " + str(incompatible)
    )

    args = TrainingArguments(**kw)


    # --------------------------------------------------------
    # 13. INICIAR TREINAMENTO
    # --------------------------------------------------------

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=trainset,
        eval_dataset=valset,
        data_collator=pad,
        callbacks=[SavePerEpoch()]
    )

    last = (
        get_last_checkpoint(str(ckp))
        if ckp.is_dir()
        else None
    )

    if last:
        info("Retomando checkpoint:", last)

    info("INICIANDO P10 SWPC - 2 EPOCAS / 500 PASSOS")

    result = trainer.train(
        resume_from_checkpoint=last
    )


    # --------------------------------------------------------
    # 14. SALVAR O MELHOR ADAPTADOR
    # --------------------------------------------------------

    best = trainer.state.best_model_checkpoint

    info("Melhor checkpoint:", best)

    model.save_pretrained(
        str(adir),
        safe_serialization=True
    )

    tok.save_pretrained(str(adir))


    metrics = {
        "model": NAME,
        "base": BASE,
        "train_sha256": TRAIN_HASH,
        "validation_sha256": VAL_HASH,
        "train_items": 1000,
        "val_items": 100,
        "train_instructions": 2000,
        "val_instructions": 200,
        "epochs": 2,
        "steps": trainer.state.global_step,
        "train_loss": float(result.training_loss),
        "best_model_checkpoint": best,
        "best_metric": trainer.state.best_metric,
        "history": trainer.state.log_history,
        "note": (
            "SWPC-BNF; 1000 caracteres distintos "
            "de alta confianca. Protocolo v0.1 draft. "
            "XGrammar nao usado no treinamento."
        )
    }

    metpath.write_text(
        json.dumps(
            metrics,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    pack_archive()

    info("TREINAMENTO P10 CONCLUIDO")

    del trainer, model

    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------
# 15. ARQUIVO FINAL
# ------------------------------------------------------------

assert ARCHIVE.is_file(), (
    "O ZIP final nao foi encontrado."
)

info(
    "ARQUIVO FINAL:",
    ARCHIVE,
    "MB:",
    round(
        ARCHIVE.stat().st_size / 1048576,
        1
    )
)

display(FileLink(str(ARCHIVE)))
