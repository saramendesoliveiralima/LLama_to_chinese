# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 50

# -*- coding: utf-8 -*-
# SWPC-BNF 06/12/2026: TREINAMENTO REVISADO (P11 ou P12)
# 1 CELULA. NAO use o adaptador anterior como modelo-base.
# Backup externo obrigatorio antes do treinamento: dataset privado do Kaggle.
import os, sys, re, json, time, gc, zipfile, shutil, hashlib, subprocess, importlib.util, inspect
from pathlib import Path
from collections import Counter

MODE = "P11"                       # P11 ou P12
REVISION = "06122026"
MODEL_ID = "meta-llama/Meta-Llama-3-8B-Instruct"
SOURCE_SHA = "bdef5a08212bc7e4b30c099eeab6b960e968fd653c2f47622148ee8c0c3522fa"
DATA_BASENAME = "SWPC_06122026_DADOS_P11_P12.zip"
RUN = MODE + "_SWPC_" + REVISION + "_REV"
RUN_DIR = Path("/kaggle/working") / RUN
INPUT_DATA = RUN_DIR / "data"
CHECKPOINTS = RUN_DIR / "checkpoints"
FINAL_ADAPTER = RUN_DIR / "adapter_final"
BACKUPS = Path("/kaggle/working") / (MODE + "_06122026_BACKUPS")
STAGING = RUN_DIR / "kaggle_remote_backup"
FINAL_ZIP = Path("/kaggle/working") / (MODE + "_06122026_RESULTADO_COMPLETO.zip")
REMOTE_HANDLE = "gabrielgasg/" + MODE.lower() + "-swpc-06122026-backups"
REMOTE_BACKUP_REQUIRED = True       # TRUE: falha de upload impede novo treino
SEED = 20261205
EPOCHS = 2 if MODE == "P11" else 3
SAVE_STEPS = 50
LR = 5e-5
MAX_LEN = 512 if MODE == "P11" else 384
NEW_TOKENS_EVAL = 48
BATCH = 1
ACCUM = 8
SYSTEM = (
  "Write Chinese character SWPC-BNF using the official two-letter primitive codes. "
  "Follow exactly the requested output format; do not expand primitive codes into characters. "
  "Do not explain your answer."
) if MODE == "P11" else (
  "You decode SWPC-BNF structural expressions written with official two-letter component codes. "
  "Reply with exactly one Chinese character. Do not explain."
)
for d in (RUN_DIR, CHECKPOINTS, BACKUPS, STAGING): d.mkdir(parents=True, exist_ok=True)

def log(*x):
    print("[" + RUN + "]", *x, flush=True)

def hash_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()

def save_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)

def safe_extract(z, dest, members=None):
    dest = Path(dest).resolve()
    names = z.namelist() if members is None else members
    for n in names:
        p = (dest / n).resolve()
        if p != dest and dest not in p.parents:
            raise RuntimeError("Caminho inseguro no ZIP: "+n)
    for n in names: z.extract(n, dest)

def zip_folder(folder, output, *, root=None):
    folder = Path(folder)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_name(output.name + ".tmp")
    with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as z:
        for f in folder.rglob("*"):
            if f.is_file(): z.write(f, f.relative_to(root or folder.parent))
    with zipfile.ZipFile(temp) as z:
        if z.testzip(): raise RuntimeError("ZIP de backup corrompido: "+str(temp))
    os.replace(temp, output)

def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]

def find_data():
    for base in (Path("/kaggle/input"), Path("/kaggle/working")):
        if not base.exists(): continue
        # Kaggle monta datasets como pastas com arquivos extraidos
        for p in base.rglob(MODE+"/manifest.json"):
            try:
                meta=json.loads(p.read_text(encoding="utf-8"))
                if meta.get("xlsx_sha256")==SOURCE_SHA:
                    return ("dir",p.parent)
            except (ValueError, OSError): pass
        # Alternativa: ZIP preservado pelo usuario
        for p in base.rglob(DATA_BASENAME):
            return ("zip",p)
    raise FileNotFoundError(
        "Adicione em Add Input o arquivo SWPC_06122026_DADOS_P11_P12.zip "
        "OU o dataset com pastas P11 e P12. Nao use a base de 05/12."
    )

kind, src = find_data()
log("Dados encontrados:",kind,src)
INPUT_DATA.mkdir(parents=True,exist_ok=True)
if kind=="zip":
    with zipfile.ZipFile(src) as z:
        if z.testzip(): raise RuntimeError("ZIP do conjunto esta corrompido")
        required = (["train_gold.jsonl","val_gold.jsonl","train_instrucoes.jsonl","val_instrucoes.jsonl","manifest.json"]
                    if MODE=="P11" else ["train.jsonl","val.jsonl","train_gold.jsonl","val_gold.jsonl","manifest.json"])
        safe_extract(z, INPUT_DATA, [MODE+"/"+n for n in required])
    source_folder=INPUT_DATA/MODE
else:
    source_folder=src
    for f in src.iterdir():
        if f.is_file(): shutil.copy2(f, INPUT_DATA/f.name)
    source_folder=INPUT_DATA
dataset_manifest=json.loads((source_folder/"manifest.json").read_text(encoding="utf-8"))
assert dataset_manifest["xlsx_sha256"]==SOURCE_SHA, "PLANILHA INCORRETA: exige revisao 06/12/2026"
if MODE=="P11":
    training=read_rows(source_folder/"train_instrucoes.jsonl")
    validation=read_rows(source_folder/"val_instrucoes.jsonl")
    tr_targets={r["item"] for r in training}; val_targets={r["item"] for r in validation}
else:
    training=read_rows(source_folder/"train.jsonl")
    validation=read_rows(source_folder/"val.jsonl")
    tr_targets={r["item"] for r in training}; val_targets={r["item"] for r in validation}
assert len(training)==2000 and len(validation)==200
assert len(tr_targets)==1000 and len(val_targets)==100 and not (tr_targets & val_targets)
if MODE=="P12":
    assert not({r["expr"] for r in training}&{r["expr"] for r in validation})
    assert all(r["task"]=="inverse_decode" and r["response"]==r["item"]
               and r["expr"] in r["prompt"] for r in training+validation)
else:
    assert set(r["task"] for r in training+validation)=={"parse","decode","validity"}
log("Auditoria OK:",len(tr_targets),"alvos treino;",len(val_targets),"alvos validacao;",len(training),"/",len(validation),"instrucoes")
log("SHA da planilha:", SOURCE_SHA)
SOURCE_DATA_HASH = dataset_manifest["train_sha256"]
HASH_ACTUAL=hash_file(source_folder / ("train_instrucoes.jsonl" if MODE=="P11" else "train.jsonl"))
assert HASH_ACTUAL==SOURCE_DATA_HASH, "HASH DO CORPUS DIVERGENTE"
run_manifest={
    **dataset_manifest,
    "run":RUN, "base_model":MODEL_ID, "epochs":EPOCHS, "seed":SEED,
    "learning_rate":LR, "max_length":MAX_LEN, "save_steps":SAVE_STEPS,
    "remote_backup":REMOTE_HANDLE, "corpus_sha256":SOURCE_DATA_HASH,
    "warning":"Avaliacoes exploratorias; nao sao testes oficiais T1-T5."
}
save_json(RUN_DIR/"manifest.json",run_manifest)

# Dependencias somente depois da auditoria.
for m,pkg in (("torch","torch"),("transformers","transformers"),
              ("peft","peft"),("accelerate","accelerate"),
              ("bitsandbytes","bitsandbytes"),("kagglehub","kagglehub")):
    if importlib.util.find_spec(m) is None:
        log("Instalando",pkg)
        subprocess.check_call([sys.executable,"-m","pip","install","-q",pkg])
import kagglehub
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TrainingArguments, Trainer, TrainerCallback, set_seed
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
assert torch.cuda.is_available(), "Ative a GPU T4 no Kaggle."
log("GPU:",torch.cuda.get_device_name(0))
TOKEN=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
    except Exception: pass
assert TOKEN, "Configure o segredo HF_TOKEN com acesso ao modelo Llama no Kaggle."
set_seed(SEED)

# O repositorio privado Kaggle e uma SEGUNDA copia; WORKING isoladamente nao e permanente.
def snapshot_remote(note, source_zip=None, zip_name="checkpoint_ultimo.zip"):
    if source_zip:
        shutil.copy2(source_zip, STAGING/zip_name)
    save_json(STAGING/"status.json",{
        "run":RUN,"source_sha256":SOURCE_SHA,"corpus_sha256":SOURCE_DATA_HASH,
        "updated_at_unix":time.time(),"note":note,
        "files":{f.name:hash_file(f) for f in STAGING.iterdir() if f.is_file() and f.name!="status.json"}
    })
    if not REMOTE_BACKUP_REQUIRED:
        log("AVISO: backup persistente desativado; risco de perder sessao.")
        return
    last_exc=None
    for attempt in range(1,4):
        try:
            kagglehub.dataset_upload(
                handle=REMOTE_HANDLE,
                local_dataset_dir=str(STAGING),
                version_notes=note
            )
            log("COPIA EXTERNA ENVIADA:",REMOTE_HANDLE,";",note)
            return
        except Exception as e:
            last_exc=e
            log("ERRO upload",attempt,repr(e)[:300])
            if attempt<3: time.sleep(15)
    raise RuntimeError(
      "BACKUP EXTERNO FALHOU. Treinamento interrompido por seguranca. "
      "Verifique login/API do Kaggle e permissoes de criacao de datasets. "
      "Arquivos locais podem ainda existir em /kaggle/working."
    ) from last_exc

def try_restore_remote_checkpoint():
    if get_last_checkpoint(str(CHECKPOINTS)): return
    locations=[]
    for base in (Path("/kaggle/input"), BACKUPS):
        if base.exists():locations += list(base.rglob("checkpoint_ultimo.zip"))
    # Pode existir uma copia em dataset privado Kaggle criado por execucao anterior.
    if REMOTE_BACKUP_REQUIRED:
        try:
            remote=Path(kagglehub.dataset_download(REMOTE_HANDLE))
            locations += list(remote.rglob("checkpoint_ultimo.zip"))
        except Exception as e:
            log("Ainda nao existe backup remoto para retomar:",str(e)[:120])
    for cpzip in locations:
        try:
            with zipfile.ZipFile(cpzip) as z:
                meta_files=[n for n in z.namelist() if n.endswith("/swpc_checkpoint_manifest.json")]
                if len(meta_files)!=1: continue
                meta=json.loads(z.read(meta_files[0]))
                if meta.get("source_sha256")!=SOURCE_SHA or meta.get("corpus_sha256")!=SOURCE_DATA_HASH: continue
                safe_extract(z,CHECKPOINTS)
            if get_last_checkpoint(str(CHECKPOINTS)):
                log("CHECKPOINT RECUPERADO:",cpzip)
                return
        except Exception as e:
            log("Backup ignorado:",str(cpzip),repr(e)[:120])

# PRIMEIRO: tenta restaurar checkpoint de uma execucao anterior.
try_restore_remote_checkpoint()
# SEGUNDO: verifica se conseguimos publicar um backup pequeno antes de gastar GPU.
# Quando ja houver checkpoint remoto, NAO sobrescrever com uma versao vazia.
if not get_last_checkpoint(str(CHECKPOINTS)):
    snapshot_remote("Teste de persistencia antes do treinamento " + RUN)
else:
    log("Checkpoint existente reconhecido; nao substituindo copia remota pelo teste vazio.")

log("Iniciando carregamento do Llama quantizado...")
tok=AutoTokenizer.from_pretrained(MODEL_ID,token=TOKEN,use_fast=True)
tok.pad_token=tok.pad_token or tok.eos_token
tok.padding_side="right"
eot=tok.convert_tokens_to_ids("<|eot_id|>")
assert isinstance(eot,int) and eot>=0

class Examples(Dataset):
    def __init__(self,rows):
        self.rows=[]
        for i,r in enumerate(rows):
            prompt_text=tok.apply_chat_template(
                [{"role":"system","content":SYSTEM},{"role":"user","content":r["prompt"]}],
                tokenize=False,add_generation_prompt=True)
            pids=tok(prompt_text,add_special_tokens=False)["input_ids"]
            aids=tok(r["response"],add_special_tokens=False)["input_ids"]+[eot]
            if len(pids)+len(aids)>MAX_LEN:
                raise RuntimeError("Exemplo excede MAX_LEN: "+str(i))
            self.rows.append({"input_ids":pids+aids, "attention_mask":[1]*(len(pids)+len(aids)),
                              "labels":[-100]*len(pids)+aids})
    def __len__(self): return len(self.rows)
    def __getitem__(self,i): return self.rows[i]

def pad_batch(batch):
    n=max(len(x["input_ids"]) for x in batch)
    return {k:torch.tensor([a[k]+[fill]*(n-len(a[k])) for a in batch],dtype=torch.long)
            for k,fill in (("input_ids",tok.pad_token_id),("attention_mask",0),("labels",-100))}
train_ds=Examples(training); val_ds=Examples(validation)
gc.collect();torch.cuda.empty_cache()
bnb=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
loadkw={"token":TOKEN,"device_map":{"":0},"quantization_config":bnb,
        "attn_implementation":"eager","low_cpu_mem_usage":True}
loadkw["dtype" if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else "torch_dtype"]=torch.float16
model=AutoModelForCausalLM.from_pretrained(MODEL_ID,**loadkw)
model.config.use_cache=False
original_dtypes={n:p.dtype for n,p in model.named_parameters()
                 if p.__class__.__name__!="Params4bit" and p.is_floating_point()}
try:
    model=prepare_model_for_kbit_training(
        model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False})
except torch.cuda.OutOfMemoryError:
    gc.collect();torch.cuda.empty_cache()
    with torch.no_grad():
        for n,p in model.named_parameters():
            p.requires_grad_(False)
            if n in original_dtypes and p.dtype!=original_dtypes[n]:
                p.data=p.data.to(original_dtypes[n])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model.enable_input_require_grads()
model=get_peft_model(model,LoraConfig(
    r=16,lora_alpha=32,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
))
def backup_checkpoint(step):
    cp=CHECKPOINTS / ("checkpoint-"+str(int(step)))
    assert cp.exists(),"Checkpoint Trainer ausente apos on_save"
    save_json(cp/"swpc_checkpoint_manifest.json",{
        "step":int(step),"source_sha256":SOURCE_SHA,"corpus_sha256":SOURCE_DATA_HASH,
        "run":RUN,"timestamp":time.time()
    })
    local=BACKUPS/"checkpoint_ultimo.zip"
    zip_folder(cp,local,root=CHECKPOINTS)
    snapshot_remote("Checkpoint " + str(step) + " de " + RUN,local)
    log("Checkpoint persistente confirmado: ",step)
class SaveCallback(TrainerCallback):
    def on_save(self,args,state,control,**kwargs):
        backup_checkpoint(state.global_step)
        return control

trainkw={
    "output_dir":str(CHECKPOINTS),"num_train_epochs":EPOCHS,
    "per_device_train_batch_size":BATCH,"per_device_eval_batch_size":1,
    "gradient_accumulation_steps":ACCUM,"learning_rate":LR,
    "lr_scheduler_type":"cosine","warmup_steps":15,
    "optim":"paged_adamw_8bit","fp16":True,"bf16":False,
    "gradient_checkpointing":True,"gradient_checkpointing_kwargs":{"use_reentrant":False},
    "save_strategy":"steps","save_steps":SAVE_STEPS,"save_total_limit":2,
    "eval_strategy":"steps","eval_steps":SAVE_STEPS,
    "load_best_model_at_end":True,"metric_for_best_model":"eval_loss","greater_is_better":False,
    "prediction_loss_only":True,"logging_steps":20,"logging_first_step":True,
    "report_to":"none","remove_unused_columns":False,"dataloader_pin_memory":False,
    "seed":SEED,"data_seed":SEED,"max_grad_norm":0.3
}
sig=inspect.signature(TrainingArguments).parameters
if "eval_strategy" not in sig:trainkw["evaluation_strategy"]=trainkw.pop("eval_strategy")
unknown=set(trainkw)-set(sig)
if unknown:raise RuntimeError("Parametros Trainer desconhecidos: "+str(unknown))
args=TrainingArguments(**trainkw)
trainer=Trainer(model=model,args=args,train_dataset=train_ds,eval_dataset=val_ds,
                data_collator=pad_batch,callbacks=[SaveCallback()])
last=get_last_checkpoint(str(CHECKPOINTS))
log("TREINANDO / RETOMANDO:",RUN,last or "zero")
result=trainer.train(resume_from_checkpoint=last)
FINAL_ADAPTER.mkdir(parents=True,exist_ok=True)
trainer.model.save_pretrained(str(FINAL_ADAPTER),safe_serialization=True)
tok.save_pretrained(str(FINAL_ADAPTER))
save_json(RUN_DIR/"metricas_treinamento.json",{
    "steps":trainer.state.global_step,"training_loss":float(result.training_loss),
    "best_eval_loss":trainer.state.best_metric,"best_checkpoint":trainer.state.best_model_checkpoint,
    "history":trainer.state.log_history,"xlsx_sha256":SOURCE_SHA,"corpus_sha256":SOURCE_DATA_HASH
})
def consolidate():
    temp=FINAL_ZIP.with_name(FINAL_ZIP.name+".tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for folder in (FINAL_ADAPTER,INPUT_DATA):
            for f in folder.rglob("*"):
                if f.is_file():z.write(f,f.relative_to(RUN_DIR))
        for fn in ("manifest.json","metricas_treinamento.json",
                   "avaliacao_100_alvos.jsonl","avaliacao_200_instrucoes.jsonl","avaliacao_resumo.json"):
            f=RUN_DIR/fn
            if f.exists():z.write(f,fn)
        cp=BACKUPS/"checkpoint_ultimo.zip"
        if cp.exists():z.write(cp,"backup/checkpoint_ultimo.zip")
    with zipfile.ZipFile(temp) as z:
        if z.testzip():raise RuntimeError("ZIP final corrompido")
    os.replace(temp,FINAL_ZIP)

# O adaptador e copiado para o Kaggle privado ANTES de qualquer avaliacao.
consolidate()
snapshot_remote("Adaptador final salvo apos treinamento " + RUN,FINAL_ZIP,"resultado_completo.zip")
log("ADAPTADOR FINAL PERSISTIDO FORA DA SESSAO:",REMOTE_HANDLE)

# Avaliacao diagnostica; esta validacao NAO substitui os conjuntos independentes T1-T5.
log("Iniciando avaliacao diagnostica:",MODE)
model.eval()
model.config.use_cache=True
predfile=RUN_DIR/("avaliacao_200_instrucoes.jsonl" if MODE=="P11" else "avaliacao_100_alvos.jsonl")
cases=validation if MODE=="P11" else [r for r in validation if r["form"]==0]
assert len(cases)==(200 if MODE=="P11" else 100)
previous={}
if predfile.exists():
    for line in predfile.read_text(encoding="utf-8").splitlines():
        try:
            row=json.loads(line);previous[int(row["index"])]=row
        except Exception:pass

def normalized(s):
    s=str(s).strip()
    for a,b in (("＜","<"),("＞",">"),("（","<"),("）",">"),("／","/"),("，",","),("：",":")):
        s=s.replace(a,b)
    return "".join(s.split())

for i,row in enumerate(cases):
    if i in previous:continue
    text_prompt=tok.apply_chat_template(
        [{"role":"system","content":SYSTEM},{"role":"user","content":row["prompt"]}],
        tokenize=False,add_generation_prompt=True)
    ids=tok(text_prompt,return_tensors="pt",add_special_tokens=False)["input_ids"].to(model.device)
    with torch.inference_mode():
        outputs=model.generate(input_ids=ids,max_new_tokens=(192 if MODE=="P11" else NEW_TOKENS_EVAL),
                               do_sample=False,pad_token_id=tok.eos_token_id)
    n_new=int(outputs.shape[-1]-ids.shape[-1])
    raw=tok.decode(outputs[0,ids.shape[-1]:],skip_special_tokens=True)
    first=next((x.strip() for x in raw.splitlines() if x.strip()),"")
    exact=int(normalized(first)==normalized(row["response"]))
    pred={"index":i,"task":row["task"],"target":row["item"],
          "prompt":row["prompt"],"gold":row["response"],"raw":raw,
          "first_line":first,"exact":exact,"n_tokens":n_new,
          "hit_limit":n_new >= (192 if MODE=="P11" else NEW_TOKENS_EVAL)}
    with predfile.open("a",encoding="utf-8") as f:
        f.write(json.dumps(pred,ensure_ascii=False)+"\n");f.flush();os.fsync(f.fileno())
    previous[i]=pred
    if (i+1)%20==0:
        log("AVALIACAO",len(previous),"/",len(cases),
            "acertos",sum(p["exact"] for p in previous.values()))
by_task={}
for task in sorted({p["task"] for p in previous.values()}):
    rs=[p for p in previous.values() if p["task"]==task]
    by_task[task]={"correct":sum(p["exact"] for p in rs),"n":len(rs),
                   "rate":sum(p["exact"] for p in rs)/len(rs)}
results={"run":RUN,"correct":sum(p["exact"] for p in previous.values()),
         "n":len(previous),"by_task":by_task,"status":"exploratorio_nao_T1_T5",
         "source_sha256":SOURCE_SHA,
         "limitations":["P11 validade usa negativos sinteticos nao arbitrados.",
                        "As amostras de treinamento/validacao nao equivalem ao T2-T5 congelado."]}
save_json(RUN_DIR/"avaliacao_resumo.json",results)
consolidate()
snapshot_remote("TREINAMENTO E AVALIACAO FINALIZADOS: "+RUN,FINAL_ZIP,"resultado_completo.zip")
log("CONCLUIDO:",RUN,"ACERTOS",results["correct"],"/",results["n"])
log("ZIP FINAL LOCAL:",FINAL_ZIP)
log("COPIA EXTERNA KAGGLE:", "https://www.kaggle.com/datasets/"+REMOTE_HANDLE)
