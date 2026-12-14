# -*- coding: utf-8 -*-
"""
P14 — SWWC-BNF / Meta Llama 3.1 8B Instruct
Treinamento QLoRA + avaliação completa em um notebook Kaggle.
Mesmo conjunto P13: 1800 palavras/3600 instrucoes, 100 palavras/200 prompts de validacao.
Quatro condicoes (800 respostas): base livre, base+XGrammar, QLoRA livre, QLoRA+XGrammar.
Saida unica: /kaggle/working/P14_SWWC_LLAMA31_COMPARATIVO_COMPLETO.zip
Requer Kaggle GPU T4, Internet e secret HF_TOKEN autorizado no repositorio da Meta.
"""
import os, sys, gc, time, json, zipfile, hashlib, math, csv, re, inspect
import subprocess, importlib.util, unicodedata, shutil
from pathlib import Path
from collections import Counter
from packaging.version import Version

EXP = "P14"
MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
TRAIN_SHA = "a173e426cfdf6a3dd44c5820dedebc214279f1fbaf29e3dfc70b9431b3c1746a"
VAL_SHA = "fecd7e4b2b24ab4bf6090e660498f61a60a62eba632f93045c16441aaa81b451"
SEED_TRAIN = 20261211
SEED_EVAL = 20261206
MAX_NEW_TOKENS = 512
CONDITIONS = ["base_free", "base_xgrammar", "qlora_free", "qlora_xgrammar"]
ROOT = Path("/kaggle/working/P14_SWWC_COMPLETO")
TRN = ROOT / "treinamento"
EVL = ROOT / "avaliacao"
CODE = ROOT / "codigo"
ADAPTER = TRN / "adapter_final"
CKPT = TRN / "checkpoints"
PRED = EVL / "predictions.jsonl"
FINAL = Path("/kaggle/working/P14_SWWC_LLAMA31_COMPARATIVO_COMPLETO.zip")
TRAIN_BACKUP = Path("/kaggle/working/P14_SWWC_TREINAMENTO_BACKUP.zip")
EVAL_BACKUP = Path("/kaggle/working/P14_SWWC_AVALIACAO_PARCIAL.zip")
SYSTEM = ("Analyze Chinese word morphology using the SWWC-BNF expressions and "
          "operator labels specified in the task. Follow exactly the requested output "
          "format; do not explain your answer.")
for d in (TRN, EVL, CODE): d.mkdir(parents=True, exist_ok=True)

def log(*a):
    print("[P14 LLAMA 3.1]", *a, flush=True)

def digest(b):
    return hashlib.sha256(b).hexdigest()

def sha_file(p):
    h = hashlib.sha256()
    with open(p,"rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()

def sanitize_json(x):
    if isinstance(x,float) and not math.isfinite(x):return None
    if isinstance(x,dict):return {str(k):sanitize_json(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [sanitize_json(v) for v in x]
    return x

def write_json(p, data):
    p = Path(p)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(sanitize_json(data),ensure_ascii=False,indent=2,
                              allow_nan=False,default=lambda x: str(x)),encoding="utf-8")
    os.replace(tmp,p)

def jlines(b):
    if isinstance(b,bytes): b = b.decode("utf-8")
    return [json.loads(line) for line in b.splitlines() if line.strip()]

def wilson(k,n):
    if not n: return [None,None]
    z = 1.96; q = k/n
    den = 1+z*z/n
    cen = (q+z*z/(2*n))/den
    half = z*math.sqrt(q*(1-q)/n+z*z/(4*n*n))/den
    return [round(max(0,cen-half),6), round(min(1,cen+half),6)]

def mcnemar(x,y):
    assert len(x)==len(y)
    a=sum(u and not v for u,v in zip(x,y))
    b=sum(v and not u for u,v in zip(x,y))
    n=a+b
    p=min(1.0, 2*sum(math.comb(n,k)*(0.5**n) for k in range(min(a,b)+1))) if n else 1.0
    return dict(A_only=a,B_only=b,discordant=n,p_exact_two_sided=p)

# Capture o codigo da celula, quando executado diretamente no Jupyter.
try:
    ip=get_ipython()
    hist=ip.history_manager.input_hist_raw
    src=hist[-1] if hist else ""
    if len(src)>12000 and "P14_SWWC_LLAMA31_COMPARATIVO_COMPLETO" in src:
        (CODE/"P14_EXECUCAO_KAGGLE.py").write_text(src,encoding="utf-8")
except Exception:
    pass

# ----- 1. Localizar os mesmos dados auditados do P13 -----
# Kaggle frequentemente extrai os ZIPs automaticamente. Suportamos arquivos soltos
# e ZIPs de entrada; arquivos de outra versao nao sao aceitos.
def load_input():
    for parent in [Path("/kaggle/input"),Path("/kaggle/working")]:
        if not parent.exists(): continue
        for root,dirs,files in os.walk(parent):
            depth=len(Path(root).relative_to(parent).parts)
            if depth>7:
                dirs[:]=[];continue
            dirs[:]=[x for x in dirs if not x.startswith(".")
                     and x not in ("checkpoints",".cache","adapter_final")]
            pp=Path(root)
            if "train_instrucoes.jsonl" in files and "val_instrucoes.jsonl" in files:
                a=(pp/"train_instrucoes.jsonl").read_bytes()
                b=(pp/"val_instrucoes.jsonl").read_bytes()
                if digest(a)==TRAIN_SHA and digest(b)==VAL_SHA:
                    extra={}
                    for n in ("MANIFESTO.json","train_gold.jsonl","val_gold.jsonl","novos_gold.jsonl"):
                        if (pp/n).is_file():extra[n]=(pp/n).read_bytes()
                    # Se os golds estiverem numa subpasta vizinha.
                    alt=pp.parent/"dados_adicionais"
                    for n in ("train_gold.jsonl","val_gold.jsonl","novos_gold.jsonl"):
                        if n not in extra and (alt/n).is_file():extra[n]=(alt/n).read_bytes()
                    return a,b,extra,str(pp)
            for fn in files:
                if not fn.lower().endswith(".zip"):continue
                # Ignora ZIPs de outros pilotos, grandes ou alheios ao P13.
                if not any(k in fn.lower() for k in ("p13","swwc_ampliado","swwc-ampliado")):
                    continue
                f=pp/fn
                try:
                    with zipfile.ZipFile(f) as z:
                        names=z.namelist()
                        for tname in names:
                            if not tname.endswith("/train_instrucoes.jsonl"):continue
                            vname=tname[:-len("train_instrucoes.jsonl")]+"val_instrucoes.jsonl"
                            if vname not in names:continue
                            a=z.read(tname);b=z.read(vname)
                            if digest(a)!=TRAIN_SHA or digest(b)!=VAL_SHA:continue
                            extra={}
                            for n in ("MANIFESTO.json","train_gold.jsonl","val_gold.jsonl","novos_gold.jsonl"):
                                prefer=[tname[:-len("train_instrucoes.jsonl")]+n]
                                prefer.extend(x for x in names if x.endswith("/"+n))
                                for hit in prefer:
                                    if hit in names:
                                        extra[n]=z.read(hit);break
                            return a,b,extra,str(f)
                except (OSError,zipfile.BadZipFile):
                    continue
    raise FileNotFoundError(
      "Dados P13 1800/100 ausentes ou SHA-256 divergente. "
      "No Kaggle use Add Input e anexe o dataset ja usado no P13 "
      "(p09-swwc-ampliado-1800-treino-100-validacao), "
      "ou o ZIP completo P13.")

train_bytes,val_bytes,extras,data_origin=load_input()
training=jlines(train_bytes);validation=jlines(val_bytes)
assert len(training)==3600 and len(validation)==200
assert len({r["item"] for r in training})==1800
assert len({r["item"] for r in validation})==100
assert not ({r["item"] for r in training}&{r["item"] for r in validation})
assert Counter(r["task"] for r in validation)=={"parse":100,"decode":51,"validity":49}
(TRN/"train_instrucoes.jsonl").write_bytes(train_bytes)
(TRN/"val_instrucoes.jsonl").write_bytes(val_bytes)
for n,b in extras.items():
    (TRN/n).write_bytes(b)
write_json(TRN/"MANIFESTO_P14.json",{
    "experiment":"P14","base_model":MODEL_ID,
    "source_experiment":"P13","data_location":data_origin,
    "train_sha256":TRAIN_SHA,"val_sha256":VAL_SHA,
    "train_words":1800,"train_prompts":3600,
    "validation_words":100,"validation_prompts":200,
    "training_seed":SEED_TRAIN,"validation_seed":SEED_EVAL,
    "purpose":"Isolar diferenca Llama 3 8B vs Llama 3.1 8B, mantendo exemplos e hiperparametros.",
    "limit":"Validacao interna reutilizada do P09 e usada durante treinamento para escolha do checkpoint; nao e conjunto independente T2-T5."})
log("DADOS VALIDADOS: 1800 palavras e 100 palavras de validacao; hashes iguais ao P13.")

# ----- 2. Instalar apenas bibliotecas necessarias, mantendo torch do Kaggle -----
requirements=[]
for mod,pkg in (("bitsandbytes","bitsandbytes>=0.45,<1"),
                ("peft","peft>=0.13,<1"),
                ("accelerate","accelerate>=1,<2"),
                ("xgrammar","xgrammar==0.2.9")):
    if importlib.util.find_spec(mod) is None: requirements.append(pkg)
if importlib.util.find_spec("transformers") is None:
    requirements.append("transformers>=4.43,<5")
else:
    try:
        from importlib.metadata import version
        if Version(version("transformers")) < Version("4.43.0"):
            requirements.append("transformers>=4.43,<5")
    except Exception:pass
if requirements:
    log("Instalando dependencias:",requirements)
    subprocess.check_call([sys.executable,"-m","pip","install","-q",*requirements])

import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,
                          Trainer,TrainingArguments,TrainerCallback,set_seed)
from transformers.trainer_utils import get_last_checkpoint
from peft import (LoraConfig, get_peft_model,prepare_model_for_kbit_training,PeftModel)
import xgrammar as xgr
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor

assert torch.cuda.is_available(), "Ative a GPU Tesla T4 no Kaggle."
log("GPU:",torch.cuda.get_device_name(0))
token=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not token:
    try:
        from kaggle_secrets import UserSecretsClient
        token=UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:pass
assert token, "No Kaggle, habilite o secret HF_TOKEN autorizado para Llama 3.1."
set_seed(SEED_TRAIN)
try:
    tok=AutoTokenizer.from_pretrained(MODEL_ID,token=token,use_fast=True)
except Exception as exc:
    raise RuntimeError(
        "Falha ao acessar Llama 3.1. Autorize o mesmo usuario no Hugging Face "
        "em https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct "
        "e habilite o secret HF_TOKEN no Kaggle.") from exc

tok.pad_token=tok.pad_token or tok.eos_token
tok.padding_side="right"
eot=tok.convert_tokens_to_ids("<|eot_id|>")
assert isinstance(eot,int) and eot>=0
EOS=[tok.eos_token_id]
if eot not in EOS:EOS.append(eot)

def quant_model():
    cfg=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                          bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
    kw=dict(token=token,device_map={"":0},quantization_config=cfg,
            attn_implementation="eager",low_cpu_mem_usage=True)
    # torch_dtype e aceito nos ambientes antigos; dtype nos mais novos.
    try:
        return AutoModelForCausalLM.from_pretrained(MODEL_ID,dtype=torch.float16,**kw)
    except TypeError as e:
        if "dtype" not in str(e):raise
        return AutoModelForCausalLM.from_pretrained(MODEL_ID,torch_dtype=torch.float16,**kw)

class Corpus(Dataset):
    def __init__(self,rows):
        self.data=[]
        for i,row in enumerate(rows):
            hist=[{"role":"system","content":SYSTEM},
                  {"role":"user","content":row["prompt"]}]
            prefix=tok.apply_chat_template(hist,tokenize=False,add_generation_prompt=True)
            p=tok(prefix,add_special_tokens=False)["input_ids"]
            a=tok(row["response"],add_special_tokens=False)["input_ids"]+[eot]
            all_ids=p+a
            assert len(all_ids)<=512 and len(a)>1,(i,len(all_ids))
            self.data.append({"input_ids":all_ids,
                              "attention_mask":[1]*len(all_ids),
                              "labels":[-100]*len(p)+a})
    def __len__(self):return len(self.data)
    def __getitem__(self,n):return self.data[n]

def collate(rows):
    m=max(len(r["input_ids"]) for r in rows)
    return {key:torch.tensor(
      [r[key]+[pad]*(m-len(r[key])) for r in rows],dtype=torch.long)
      for key,pad in (("input_ids",tok.pad_token_id),
                      ("attention_mask",0),("labels",-100))}

def zip_folder(dest,include_adapter=True):
    tmp=dest.with_suffix(dest.suffix+".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=2,allowZip64=True) as z:
        for p in sorted(ROOT.rglob("*")):
            if not p.is_file() or p.suffix==".tmp":continue
            if CKPT in p.parents:continue
            if not include_adapter and ADAPTER in p.parents:continue
            z.write(p,p.relative_to(ROOT.parent))
    os.replace(tmp,dest)

# ----- 3. Treinamento P14 com a mesma configuracao fundamental do P13 -----
metrics_path=TRN/"metricas.json"
finished_train=ADAPTER/"adapter_model.safetensors"
if not (finished_train.is_file() and metrics_path.is_file()):
    log("TREINANDO Llama 3.1 8B / QLoRA NF4, 2 epocas...")
    model=quant_model()
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(
        model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False})
    model=get_peft_model(model,LoraConfig(
        r=16,lora_alpha=32,lora_dropout=0.05,bias="none",task_type="CAUSAL_LM",
        target_modules=["q_proj","k_proj","v_proj","o_proj",
                        "gate_proj","up_proj","down_proj"]))
    log("LoRA treinavel:",sum(x.numel() for x in model.parameters() if x.requires_grad))
    class SaveBackups(TrainerCallback):
        def on_save(self,args,state,control,**kwargs):
            log("CHECKPOINT passo",state.global_step,"epoch",state.epoch)
            kwargs["model"].save_pretrained(str(ADAPTER),safe_serialization=True)
            tok.save_pretrained(str(ADAPTER))
            write_json(TRN/"progresso.json",
                {"global_step":state.global_step,"epoch":state.epoch,
                 "history":state.log_history})
            zip_folder(TRAIN_BACKUP)
            return control
    kw=dict(output_dir=str(CKPT),num_train_epochs=2,
      per_device_train_batch_size=1,per_device_eval_batch_size=1,
      gradient_accumulation_steps=8,learning_rate=5e-5,
      lr_scheduler_type="cosine",warmup_steps=27,
      optim="paged_adamw_8bit",fp16=True,bf16=False,
      gradient_checkpointing=True,
      gradient_checkpointing_kwargs={"use_reentrant":False},
      save_strategy="steps",save_steps=200,save_total_limit=2,
      load_best_model_at_end=True,metric_for_best_model="eval_loss",
      greater_is_better=False,logging_steps=20,logging_first_step=True,
      report_to="none",remove_unused_columns=False,dataloader_pin_memory=False,
      seed=SEED_TRAIN,data_seed=SEED_TRAIN,max_grad_norm=0.3)
    argnames=inspect.signature(TrainingArguments).parameters
    kw["eval_strategy" if "eval_strategy" in argnames else "evaluation_strategy"]="steps"
    kw["eval_steps"]=200
    args=TrainingArguments(**kw)
    trainset=Corpus(training);validset=Corpus(validation)
    trainer=Trainer(model=model,args=args,train_dataset=trainset,
                    eval_dataset=validset,data_collator=collate,
                    callbacks=[SaveBackups()])
    resumed=get_last_checkpoint(str(CKPT)) if CKPT.is_dir() else None
    if resumed:log("RETOMANDO:",resumed)
    result=trainer.train(resume_from_checkpoint=resumed)
    model.save_pretrained(str(ADAPTER),safe_serialization=True)
    tok.save_pretrained(str(ADAPTER))
    write_json(metrics_path,{
      "experiment":EXP,"base":MODEL_ID,"steps":trainer.state.global_step,
      "epochs":2,"train_loss":float(result.training_loss),
      "best_checkpoint":trainer.state.best_model_checkpoint,
      "best_eval_loss":trainer.state.best_metric,
      "train_sha256":TRAIN_SHA,"val_sha256":VAL_SHA,
      "hyperparameters":{k:v for k,v in kw.items() if
           k not in ("output_dir",)},"history":trainer.state.log_history})
    zip_folder(TRAIN_BACKUP)
    log("TREINO CONCLUIDO. Adaptador SHA:",sha_file(finished_train))
    del trainer,model,trainset,validset
    gc.collect()
    torch.cuda.empty_cache()
else:
    m=json.loads(metrics_path.read_text(encoding="utf-8"))
    assert m["base"]==MODEL_ID and m["train_sha256"]==TRAIN_SHA
    log("Treinamento P14 ja existe; nao vou repetir.")

# ----- 4. Avaliacao com o MESMO scorer e gramaticas do P13 -----
AR={"CO-ANT/":{2},"CO-CAT/":{2},"CO-SEQ/":{2},"CO-SYN/":{2},"CO/":{2},
    "DC/":{2},"DISJ/":{2},"MH-ADV/":{2},"MH-ATT/":{2},"MH-CLS/":{2},
    "MH-LOC/":{2},"MH-SIM/":{2},"MH/":{2},"PRA/":{1},"PRE/":{2},
    "RC/":{2},"RED-DEG/":{1},"RED-DIST/":{1},"RED-KIN/":{1},
    "RED-TRY/":{1},"RED/":{1},"REP/":{2},"SUF/":{2},"VO/":{2}}
RX=re.compile(r"([A-Za-z][A-Za-z0-9-]*[/‡])<")
FW={i:chr(i-0xFEE0) for i in range(0xFF01,0xFF5F)}
FW[0x3000]=" "
HAN=r"[\u3400-\u9fff\U00020000-\U0002a6df\u2e80-\u2eff\uf900-\ufaff]"
HAN_FULL=re.compile(HAN+r"{1,8}\Z")
def norm(s):
    return re.sub(r"\s+","",unicodedata.normalize("NFC",str(s)).translate(FW)).replace("(","<").replace(")",">")
def parse_tree(exp):
    exp=norm(exp)
    def walk(i):
        mt=RX.match(exp,i)
        if mt:
            op=mt.group(1);i=mt.end();kids=[]
            while True:
                child,i=walk(i);kids.append(child)
                if i>=len(exp):raise ValueError("estrutura incompleta")
                if exp[i]==">":i+=1;break
                if exp[i]!=",":raise ValueError("separador invalido")
                i+=1
            if len(kids) not in AR.get(op,set()):raise ValueError("aridade invalida")
            return (op,kids),i
        j=i
        while j<len(exp) and exp[j] not in ",<>":j+=1
        leaf=exp[i:j]
        if not (HAN_FULL.fullmatch(leaf) or re.fullmatch("[A-Za-z]{2}",leaf)):
            raise ValueError("folha invalida")
        return leaf,j
    tr,pos=walk(0)
    if pos!=len(exp) or isinstance(tr,str):raise ValueError("raiz invalida")
    return tr
def scorer(raw,row,hit_limit):
    task=row["task"];target=row["item"];gold=row["response"]
    lines=[x.strip() for x in raw.split("</think>")[-1].splitlines() if x.strip()]
    result={"extracted":"","S":None,"C":None,"J":None,"F":0,
            "exact":0,"D":int(hit_limit),"error_type":"unparsed"}
    if task=="parse":
        cand=next((x for x in lines if re.match(r"^\S+\s*=\s*\S+",x)),None)
        if not cand:return result
        lhs,expr=[x.strip() for x in cand.split("=",1)]
        result["extracted"]=cand
        try:parse_tree(expr)
        except ValueError:
            result["error_type"]="bad_structure";return result
        result["F"]=int(HAN_FULL.fullmatch(lhs) is not None)
        result["C"]=int(lhs==target)
        result["S"]=int(norm(expr)==norm(gold.split("=",1)[1]))
        result["exact"]=int(bool(result["S"] and result["C"]))
        result["error_type"]="" if result["exact"] else "different_expression_or_word"
    elif task=="decode":
        cand=next((x for x in lines if HAN_FULL.fullmatch(x)),None)
        if not cand:return result
        result["extracted"]=cand;result["F"]=1
        result["C"]=int(cand==gold);result["exact"]=result["C"]
        result["error_type"]="" if result["exact"] else "different_word"
    elif task=="validity":
        cand=next((x for x in lines if re.fullmatch(r"(VALID|INVALID)\s*;\s*(.+)",x,re.I)),None)
        if not cand:return result
        lab,corr=[x.strip() for x in cand.split(";",1)]
        g_lab,g_corr=[x.strip() for x in gold.split(";",1)]
        if corr!="-":
            try:parse_tree(corr)
            except ValueError:
                result["error_type"]="bad_correction";return result
        result["extracted"]=cand;result["F"]=1
        result["J"]=int(lab.upper()==g_lab)
        result["S"]=int(norm(corr)==norm(g_corr))
        result["exact"]=int(bool(result["J"] and result["S"]))
        result["error_type"]="" if result["exact"] else "wrong_judgment_or_correction"
    result["D"]=int(bool(hit_limit) or
       (len(raw)>80 and any(raw.count(q)>=3 for q in (raw[:20],raw[10:30]))) or
       (len(raw)>90 and row["prompt"] in raw))
    return result

for row in validation:
    if row["task"]=="parse":
        lhs,expr=row["response"].split("=",1)
        assert lhs.strip()==row["item"] and HAN_FULL.fullmatch(lhs.strip())
        parse_tree(expr)
    elif row["task"]=="decode":
        assert HAN_FULL.fullmatch(row["response"])
    else:
        lab,corr=[s.strip() for s in row["response"].split(";",1)]
        assert lab in ("VALID","INVALID")
        if corr!="-":parse_tree(corr)

def compile_grammars(model):
    # Replica literalmente gramaticas da avaliacao P13.
    vocab=model.get_output_embeddings().weight.shape[0]
    comp=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(
        tok,vocab_size=vocab,stop_token_ids=EOS))
    arities=sorted({n for nums in AR.values() for n in nums})
    def make(task,target=""):
        txt=[r"han ::= [\u3400-\u9fff\U00020000-\U0002a6df\u2e80-\u2eff\uf900-\ufaff]",
             r"leaf ::= han{1,8} | [A-Za-z] [A-Za-z]"]
        for n in arities:
            ops=sorted(k for k,v in AR.items() if n in v)
            txt.append("op"+str(n)+" ::= "+" | ".join(json.dumps(o,ensure_ascii=False) for o in ops))
        for depth in range(7):
            child="leaf" if depth==0 else "expr"+str(depth-1)
            roots=['op'+str(n)+' "<" '+(' "," '.join([child]*n))+' ">"' for n in arities]
            txt.append("expr"+str(depth)+" ::= "+" | ".join(["leaf"]+roots))
            txt.append("tree"+str(depth)+" ::= "+" | ".join(roots))
        if task=="parse":root=json.dumps(target+" = ",ensure_ascii=False)+" tree6"
        elif task=="decode":root="han{1,8}"
        elif task=="validity":root='"VALID; -" | "INVALID; " tree6'
        else:raise ValueError(task)
        return "root ::= "+root+"\n"+"\n".join(txt)+"\n"
    compiled={}
    for task in ("parse","decode","validity"):
        targets=sorted({r["item"] for r in validation if r["task"]=="parse"}) if task=="parse" else [""]
        for target in targets:
            compiled[(task,target)]=comp.compile_grammar(make(task,target))
    for r in validation:
        key=(r["task"],r["item"] if r["task"]=="parse" else "")
        m=xgr.GrammarMatcher(compiled[key])
        assert m.accept_string(r["response"]) and m.is_completed(),("Gold nao aceito",r["item"])
    return compiled

signature=digest(json.dumps({
    "experiment":"P14","model":MODEL_ID,"train_hash":TRAIN_SHA,"val_hash":VAL_SHA,
    "adapter_hash":sha_file(finished_train),"conditions":CONDITIONS,
    "generation_limit":MAX_NEW_TOKENS,"seed":SEED_EVAL
    },sort_keys=True).encode())
config_path=EVL/"config.json"
CONFIG={
 "experiment":"P14_SWWC_LLAMA31","base_model":MODEL_ID,
 "data_origin_experiment":"P13","train_sha256":TRAIN_SHA,"validation_sha256":VAL_SHA,
 "adapter_sha256":sha_file(finished_train),
 "conditions":CONDITIONS,"n_validation_prompts":200,"expected_predictions":800,
 "seed":SEED_EVAL,"max_new_tokens":MAX_NEW_TOKENS,"decoding":"greedy; do_sample=False",
 "same_scorer_as":"P13 SWWC 11122026",
 "status":"validacao interna exploratoria; nao equivale a T2-T5",
 "signature":signature}
if config_path.is_file():
    assert json.loads(config_path.read_text(encoding="utf-8"))["signature"]==signature, (
       "Configuracao anterior incompatível: nao misturar duas rodadas.")
write_json(config_path,CONFIG)

def summarize(records):
    by={(r["index"],r["condition"]):r for r in records}
    assert len(by)==len(records),"Predicoes duplicadas."
    result={"experiment":"P14","complete":len(records)==800,
            "n_done":len(records),"n_expected":800,"conditions":{}}
    for c in CONDITIONS:
        rs=[by[(i,c)] for i in range(200) if (i,c) in by]
        n=len(rs);k=sum(r["exact"] for r in rs)
        res={"correct":k,"n":n,"accuracy":k/n if n else None,
             "wilson_95":wilson(k,n),
             "F":sum(r["F"] for r in rs),"D":sum(r["D"] for r in rs),"by_task":{}}
        for task in ("parse","decode","validity"):
            group=[r for r in rs if r["task"]==task]
            nn=len(group);kk=sum(r["exact"] for r in group)
            res["by_task"][task]={"correct":kk,"n":nn,
                "accuracy":kk/nn if nn else None,"wilson_95":wilson(kk,nn)}
        result["conditions"][c]=res
    if len(records)==800:
        for a,b in (("base_free","qlora_free"),("base_xgrammar","qlora_xgrammar"),
                    ("qlora_free","qlora_xgrammar")):
            result[f"mcnemar_{a}_vs_{b}"]=mcnemar(
                [by[(i,a)]["exact"] for i in range(200)],
                [by[(i,b)]["exact"] for i in range(200)])
    write_json(EVL/"scores.json",result)
    with (EVL/"respostas_por_item.csv").open("w",encoding="utf-8-sig",newline="") as f:
        cols=["index","condition","task","item","gold","raw_output","extracted",
              "exact","S","C","J","F","D","n_tokens","hit_limit"]
        w=csv.DictWriter(f,fieldnames=cols)
        w.writeheader()
        for r in sorted(records,key=lambda r:(r["condition"],r["index"])):
            w.writerow({col:r.get(col) for col in cols})
    return result

if PRED.is_file():
    records=jlines(PRED.read_bytes())
else:
    records=[]
done=set()
for r in records:
    assert r["signature"]==signature,"Checkpoint de outro modelo."
    assert r["condition"] in CONDITIONS and 0<=r["index"]<200
    i=r["index"]
    assert r["prompt"]==validation[i]["prompt"] and r["gold"]==validation[i]["response"]
    assert (i,r["condition"]) not in done
    done.add((i,r["condition"]))
log("INFERENCIAS PREEXISTENTES:",len(records),"/800")

def backup_partial():
    summarize(records)
    tmp=EVAL_BACKUP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(EVL.iterdir()):
            if p.is_file() and p.suffix!=".tmp":
                z.write(p,"P14_SWWC_COMPLETO/avaliacao/"+p.name)
    os.replace(tmp,EVAL_BACKUP)

def infer_one(model,grammars,cond,i):
    row=validation[i]
    prompt=tok.apply_chat_template(
       [{"role":"system","content":SYSTEM},
        {"role":"user","content":row["prompt"]}],
       tokenize=False,add_generation_prompt=True)
    tensors=tok(prompt,return_tensors="pt",add_special_tokens=False).to("cuda:0")
    opts=dict(do_sample=False,num_beams=1,max_new_tokens=MAX_NEW_TOKENS,
              pad_token_id=tok.eos_token_id,eos_token_id=EOS,use_cache=True)
    if cond.endswith("_xgrammar"):
        key=(row["task"],row["item"] if row["task"]=="parse" else "")
        opts["logits_processor"]=[XGrammarProcessor(grammars[key])]
    start=time.time()
    with torch.inference_mode():
        gen=model.generate(**tensors,**opts)
    new=gen[0,tensors["input_ids"].shape[1]:]
    raw=tok.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    hit=bool(new.numel()>=MAX_NEW_TOKENS and int(new[-1]) not in EOS)
    rec={"signature":signature,"index":i,"condition":cond,
         "item":row["item"],"task":row["task"],
         "prompt":row["prompt"],"gold":row["response"],
         "raw_output":raw,"n_tokens":int(new.numel()),
         "hit_limit":hit,"time_s":round(time.time()-start,2)}
    rec.update(scorer(raw,row,hit))
    return rec

if len(records)<800:
    gc.collect();torch.cuda.empty_cache()
    set_seed(SEED_EVAL)
    log("CARREGANDO LLAMA 3.1 BASE: avaliacao nas mesmas 200 instrucoes.")
    base=quant_model()
    base.config.use_cache=True
    base.eval()
    grammars=compile_grammars(base)
    log("GRAMATICAS XGRAMMAR ACEITARAM 200/200 GABARITOS.")
    for cond in CONDITIONS:
        if cond=="qlora_free":
            log("CARREGANDO ADAPTADOR P14; SEM REFAZER O TREINAMENTO.")
            base=PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False,
                                          adapter_name="P14")
            base.eval()
        log("AVALIANDO:",cond)
        for i in range(200):
            if (i,cond) in done:continue
            rec=infer_one(base,grammars,cond,i)
            with PRED.open("a",encoding="utf-8") as f:
                f.write(json.dumps(rec,ensure_ascii=False)+"\n")
                f.flush();os.fsync(f.fileno())
            records.append(rec);done.add((i,cond))
            if len(records)%10==0:
                backup_partial()
                log("INFERENCIAS",len(records),"/800","condicao:",cond)
    del base
    gc.collect();torch.cuda.empty_cache()

assert len(records)==800
results=summarize(records)
(TRN/"VALIDACAO_PROVENIENCIA.txt").write_text(
   "P14 treinou com o mesmo train SHA-256 e val SHA-256 do P13. "
   "O dataset de validacao foi reutilizado; avaliacao exploratoria.\n",encoding="utf-8")
(ROOT/"LEIA_PRIMEIRO.txt").write_text(
    "P14 — SWWC Llama 3.1 8B Instruct\n"
    "treinamento/: 1800 palavras, 3600 instrucoes, adaptador QLoRA, metricas.\n"
    "avaliacao/: 800 predições, resultados por item, Wilson 95%, McNemar.\n"
    "codigo/: script editavel quando capturado pelo notebook.\n"
    "Mesmos 100 alvos do P09/P13. Base Meta nao incluida no ZIP.\n"
    "Houve escolha do checkpoint usando a validacao: nao eh um teste independente.\n",
    encoding="utf-8")
write_json(ROOT/"MANIFESTO_DO_PACOTE.json",{
    "experiment":EXP,"name":"P14 SWWC Llama 3.1","model_id":MODEL_ID,
    "train_data_sha256":TRAIN_SHA,"val_data_sha256":VAL_SHA,
    "adapter_sha256":sha_file(finished_train),
    "training": {"words":1800,"instructions":3600},
    "validation":{"words":100,"instructions":200},
    "prediction_conditions":CONDITIONS,
    "predictions_expected":800,"predictions_real":len(records),
    "source_data":data_origin,
    "artifact_limitation":"Pesos do Llama base nao incluidos."})
zip_folder(FINAL)
with zipfile.ZipFile(FINAL) as z:
    assert z.testzip() is None
    assert any(n.endswith("adapter_final/adapter_model.safetensors") for n in z.namelist())
    assert any(n.endswith("predictions.jsonl") for n in z.namelist())
    assert len(jlines(z.read("P14_SWWC_COMPLETO/avaliacao/predictions.jsonl")))==800
log("P14 COMPLETO:",FINAL,"MB:",round(FINAL.stat().st_size/1048576,1))
for cond,sc in results["conditions"].items():
    log(cond,sc["correct"],"/200; GERACAO",sc["by_task"]["parse"]["correct"],"/100")
try:
    from IPython.display import display,FileLink
    display(FileLink(str(FINAL)))
except ImportError:pass