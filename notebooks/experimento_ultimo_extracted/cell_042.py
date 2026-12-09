# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 42


# P09 SWWC — RECUPERAR O TREINAMENTO SEM RECARREGAR O LLAMA
import inspect, json, gc
import torch
from transformers import TrainingArguments, Trainer
from transformers.trainer_utils import get_last_checkpoint
from IPython.display import display, FileLink

necessarios = [
    "model", "tok", "kw", "trainset", "valset",
    "pad", "SavePerEpoch", "ckp", "adir", "OUT",
    "metpath", "ARCHIVE", "pack_archive",
    "NAME", "BASE", "TRAIN_HASH", "VAL_HASH", "info"
]
faltando = [n for n in necessarios if n not in globals()]
assert not faltando, (
    "O kernel foi reiniciado ou perdeu variaveis: " + str(faltando)
)

# Transformers 5: warmup_ratio foi substituido por warmup_steps.
# 2000 instrucoes x 2 epocas / acumulacao 8 = 500 passos.
# 3% de 500 = 15 passos de aquecimento.
kw.pop("warmup_ratio", None)
kw["warmup_steps"] = 15

parametros = set(inspect.signature(TrainingArguments).parameters)
incompativeis = sorted(set(kw) - parametros)
assert not incompativeis, (
    "Outros parametros incompativeis: " + str(incompativeis)
)

args = TrainingArguments(**kw)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=trainset,
    eval_dataset=valset,
    data_collator=pad,
    callbacks=[SavePerEpoch()]
)

last = get_last_checkpoint(str(ckp)) if ckp.is_dir() else None
if last:
    info("Retomando checkpoint:", last)

info("INICIANDO P09 SWWC - 2 EPOCAS / 500 PASSOS")
resultado = trainer.train(resume_from_checkpoint=last)

melhor = trainer.state.best_model_checkpoint
info("Melhor checkpoint:", melhor)

model.save_pretrained(str(adir), safe_serialization=True)
tok.save_pretrained(str(adir))

metricas = {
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
    "train_loss": float(resultado.training_loss),
    "best_model_checkpoint": melhor,
    "best_metric": trainer.state.best_metric,
    "history": trainer.state.log_history,
    "warning": (
        "PRA: 2 exemplos no treino e 0 na validacao; "
        "RED2: nenhum exemplo explicito. "
        "XGrammar nao usado no treinamento."
    )
}

metpath.write_text(
    json.dumps(metricas, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

pack_archive()

info("TREINAMENTO P09 CONCLUIDO")
info("ZIP FINAL:", ARCHIVE)
info("Tamanho (MB):", round(ARCHIVE.stat().st_size / 1048576, 1))

display(FileLink(str(ARCHIVE)))
