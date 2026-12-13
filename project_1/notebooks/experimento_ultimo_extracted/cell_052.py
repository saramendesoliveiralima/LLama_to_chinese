# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 52

# -*- coding: utf-8 -*-
# P11 / SWPC-BNF / 06-12-2026
# AVALIACAO COMPARATIVA DAS QUATRO CONDICOES (SEM TREINAMENTO)
# Llama 3 8B ORIGINAL / ORIGINAL+XGrammar / P11 QLoRA / P11 QLoRA+XGrammar
# 200 instrucoes revisadas x 4 condicoes = 800 inferencias (greedy).
# Resultados sao exploratorios, NAO protocolo oficial T1-T5.
import os, sys, gc, re, io, json, csv, uuid, time, shutil, zipfile, hashlib
import importlib.util, subprocess, inspect, math, unicodedata, random
from collections import Counter, defaultdict
from pathlib import Path

BASE="meta-llama/Meta-Llama-3-8B-Instruct"
SOURCE_REVISION="06122026"
EXPECTED_XLSX_SHA="bdef5a08212bc7e4b30c099eeab6b960e968fd653c2f47622148ee8c0c3522fa"
EXPECTED_VAL_SHA="54925636aa99c68ac68a5663c022cc6b0665303d5f429409971a222430ad89b6"
EXPECTED_ADAPTER_SHA="c1ac64d2f22335fe74e8742e05abdc2f9676c53acd19b4f69b8acae760308759"
CONDITIONS=("base_free","base_xgrammar","qlora_free","qlora_xgrammar")
MAX_NEW_TOKENS=512
SAVE_EVERY=20
SEED=20261206
REMOTE_HANDLE="gabrielgasg/p11-swpc-06122026-avaliacao4"
REMOTE_REQUIRED=True  # Falha de backup persistente para a execucao.
OUT=Path("/kaggle/working/P11_SWPC_06122026_AVALIACAO_4")
UP=Path("/kaggle/working/P11_SWPC_06122026_BACKUP_REMOTO_AVALIACAO")
FINAL=Path("/kaggle/working/P11_SWPC_06122026_COMPARATIVO_COMPLETO.zip")
PRED=OUT/"predictions.jsonl"
ORIGINAL=OUT/"P11_06122026_RESULTADO_COMPLETO.zip"
ADAPTER=OUT/"adapter_final"
for p in (OUT,UP,ADAPTER):p.mkdir(parents=True,exist_ok=True)

def log(*xs):print("[P11 COMPARATIVO]",*xs,flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def write_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_suffix(p.suffix+".tmp")
 tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
 os.replace(tmp,p)
def load_jsonl(p):
 if not Path(p).exists():return []
 return [json.loads(s) for s in Path(p).read_text(encoding="utf8").splitlines() if s.strip()]
def safe_zip_member(z,member):
 assert member in z.namelist(),"ZIP sem "+member
 return z.read(member)
def prepare_source(path):
 with zipfile.ZipFile(path) as z:
  if z.testzip():raise RuntimeError("ZIP P11 corrompido")
  manifest=json.loads(safe_zip_member(z,"manifest.json"))
  assert manifest["xlsx_sha256"]==EXPECTED_XLSX_SHA, "P11 nao e da revisao 06/12"
  val=safe_zip_member(z,"data/P11/val_instrucoes.jsonl")
  assert digest(val)==EXPECTED_VAL_SHA,"Validacao do P11 diferente da auditada"
  ah=digest(safe_zip_member(z,"adapter_final/adapter_model.safetensors"))
  assert ah==EXPECTED_ADAPTER_SHA,"Adaptador P11 diferente do esperado"
  train_gold=[json.loads(s) for s in safe_zip_member(z,"data/P11/train_gold.jsonl").decode("utf8").splitlines() if s.strip()]
  val_gold=[json.loads(s) for s in safe_zip_member(z,"data/P11/val_gold.jsonl").decode("utf8").splitlines() if s.strip()]
  rows=[json.loads(s) for s in val.decode("utf8").splitlines() if s.strip()]
  assert len(rows)==200 and Counter(r["task"] for r in rows)=={"parse":100,"decode":50,"validity":50}
  assert len({r["item"] for r in rows})==100
  for entry in z.namelist():
   if entry.startswith("adapter_final/") and not entry.endswith("/"):
    dest=OUT/entry
    assert dest.resolve().is_relative_to(ADAPTER.resolve()),"Caminho inseguro"
    dest.parent.mkdir(parents=True,exist_ok=True)
    with z.open(entry) as fi,open(dest,"wb") as fo:shutil.copyfileobj(fi,fo)
 return manifest,rows,train_gold+val_gold

def locate_source():
 # P11 original ja baixado: anexar no Kaggle em Add Input.
 for root in (Path("/kaggle/input"),Path("/kaggle/working")):
  if not root.exists():continue
  for p in root.rglob("*.zip"):
   if p.resolve()==FINAL.resolve() or p.resolve()==ORIGINAL.resolve():continue
   if p.name not in ("P11_06122026_RESULTADO_COMPLETO.zip","resultado_completo.zip"):
    continue
   try:
    with zipfile.ZipFile(p) as z:
     if "adapter_final/adapter_model.safetensors" not in z.namelist():continue
     if digest(z.read("adapter_final/adapter_model.safetensors"))!=EXPECTED_ADAPTER_SHA:continue
     return p
   except (OSError,zipfile.BadZipFile):pass
 return None

# PREPARO DO ARQUIVO, SEM GPU. Se nao houver Add Input,
# recuperar o ZIP salvo pelo proprio treinamento P11 no Kaggle privado.
source=locate_source()
if source is None:
 log("P11 ZIP ausente em Add Input. Tentando recuperar do dataset privado do P11...")
 import kagglehub
 for member in ("resultado_completo.zip","P11_06122026_RESULTADO_COMPLETO.zip"):
  try:
   source=Path(kagglehub.dataset_download("gabrielgasg/p11-swpc-06122026-backups",path=member))
   if source.is_dir():source=source/member
   with zipfile.ZipFile(source) as z:
    if digest(z.read("adapter_final/adapter_model.safetensors"))!=EXPECTED_ADAPTER_SHA:
     source=None;continue
   break
  except Exception as e:
   log("Fonte remota nao obtida:",str(e)[:160])
   source=None
if source is None:
 raise FileNotFoundError("Adicione em Add Input o Dataset P11 com resultado_completo.zip (ou envie P11_06122026_RESULTADO_COMPLETO.zip como Dataset). SEM TREINAMENTO INICIADO.")
log("ARQUIVO P11 AUDITADO:",source)
manifest,validation,allgold=prepare_source(source)
if not ORIGINAL.exists() or filehash(ORIGINAL)!=filehash(source):shutil.copy2(source,ORIGINAL)
assert filehash(ORIGINAL)==filehash(source)
log("Adaptador revisado SHA:",EXPECTED_ADAPTER_SHA)
log("Validacao revisada:",len(validation),"instrucoes")
signature=digest(json.dumps({
 "base":BASE,"revision":SOURCE_REVISION,"adapter_sha":EXPECTED_ADAPTER_SHA,
 "val_sha":EXPECTED_VAL_SHA,"conditions":CONDITIONS,"seed":SEED,
 "max_new_tokens":MAX_NEW_TOKENS,"protocol":"exploratorio_06dez_v1",
},sort_keys=True).encode())
config={
 "signature":signature,"model_base":BASE,"source_revision":SOURCE_REVISION,
 "source_xlsx_sha256":EXPECTED_XLSX_SHA,"source_validation_sha256":EXPECTED_VAL_SHA,
 "adapter_model_sha256":EXPECTED_ADAPTER_SHA,"conditions":list(CONDITIONS),
 "n_examples":len(validation),"n_expected_predictions":len(validation)*len(CONDITIONS),
 "temperature":0,"do_sample":False,"seed":SEED,"max_new_tokens":MAX_NEW_TOKENS,
 "system_prompt":("Write Chinese character SWPC-BNF using the official two-letter primitive codes. "
                  "Follow exactly the requested output format; do not expand primitive codes into characters. "
                  "Do not explain your answer."),
 "evaluation_status":"EXPLORATORIO_NAO_T1_T5",
 "notes":"Validade inclui negativos sinteticos nao arbitrados; XGrammar limita FORMATO, nao correção semantica.",
 "remote_dataset":REMOTE_HANDLE
}
write_json(OUT/"config.json",config)
(OUT/"LEIA_PRIMEIRO.md").write_text(
 "# P11 SWPC-BNF — avaliacao comparativa exploratoria\n\n"
 "Quatro condicoes sobre as mesmas 200 instrucoes de validacao da planilha de 06/12/2026:\n"
 "base_free, base_xgrammar, qlora_free, qlora_xgrammar.\n"
 "Nenhum treinamento ocorre neste notebook.\n\n"
 "O XGrammar restringe os formatos, codigos de duas letras, operadores e aridades observados na base.\n"
 "Para parse, o prefixo do caractere pedido e fixado conforme o enunciado.\n"
 "Avaliacao diagnostica NAO substitui T1–T5 do professor Li.\n"
 "A avaliacao de validade usa exemplos negativos sinteticos, nao arbitrados.\n"
 "O modelo original Llama 3 8B nao e embalado: seu identificador consta em config.json.\n"
 "O arquivo ZIP original P11 e preservado integralmente como subarquivo.\n",
 encoding="utf8")
# Construir aridades somente do corpus revisado, jamais da saida do modelo.
RX=re.compile(r"([A-Za-z][A-Za-z0-9-]*[/‡]?)<")
AR=defaultdict(set)
for sample in allgold:
 s=sample["expr"]
 for match in RX.finditer(s):
  dep=0;n=1;i=match.end()
  while i<len(s):
   c=s[i]
   if c=="<":dep+=1
   elif c==">":
    if dep==0:break
    dep-=1
   elif c=="," and dep==0:n+=1
   i+=1
  if i==len(s):raise ValueError("Expressao gold invalida: "+s)
  AR[match.group(1)].add(n)
assert AR and all(k in AR for k in ("LR/","TB/"))
GOLD_BY_TASK=Counter(r["task"] for r in validation)
log("OPERADORES/ARIDADES:",dict(AR))

# Verificador independente de sintaxe (nao confundir validade formal com acerto semantico).
FW={i:chr(i-0xFEE0) for i in range(0xFF01,0xFF5F)}
FW[0x3000]=" "
def normalize(s):
 s=unicodedata.normalize("NFC",str(s)).translate(FW)
 s=re.sub(r"\s+","",s).replace("(","<").replace(")",">")
 return s
def parse_tree(s):
 s=normalize(s)
 def node(i):
  m=RX.match(s,i)
  if m:
   op=m.group(1);i=m.end();kids=[]
   while True:
    child,i=node(i);kids.append(child)
    if i>=len(s):raise ValueError("composicao truncada")
    if s[i]==">":i+=1;break
    if s[i]!=",":raise ValueError("pontuacao invalida")
    i+=1
   if len(kids) not in AR.get(op,set()):raise ValueError("operador/aridade")
   return (op,kids),i
  j=i
  while j<len(s) and s[j] not in ",<>":j+=1
  leaf=s[i:j]
  if not re.fullmatch("[A-Za-z]{2}",leaf):raise ValueError("codigo de componente invalido")
  return leaf,j
 tree,i=node(0)
 if i!=len(s) or isinstance(tree,str):raise ValueError("raiz invalida")
 return tree

# Validar gabaritos ANTES de gastar GPU.
for item in validation:
 t=item["task"];gold=item["response"]
 if t=="parse":
  lhs,expr=gold.split("=",1)
  assert lhs.strip()==item["item"]
  parse_tree(expr)
 elif t=="decode":
  assert len(gold)==1 and "\u3400"<=gold<="\u9fff"
 elif t=="validity":
  a,b=[q.strip() for q in gold.split(";",1)]
  assert a in ("VALID","INVALID")
  if b!="-":parse_tree(b)
log("Todos os 200 gabaritos aceitos pelo verificador de sintaxe.")

# Checkpoints remotos SALVOS E CONFIRMADOS A CADA 20 RESPOSTAS.
import kagglehub
CASES=[(i,c) for c in CONDITIONS for i in range(len(validation))]
KEYS=set(CASES)
def validated_rows(rs):
 out={}
 for r in rs:
  assert r.get("signature")==signature,"Checkpoint pertence a outro experimento."
  k=(int(r["index"]),r["condition"])
  assert k in KEYS,"Condicao ou indice desconhecido"
  assert k not in out,"Duplicidade no checkpoint"
  out[k]=r
 return out
remote=[]
try:
 directory=Path(kagglehub.dataset_download(REMOTE_HANDLE))
 m=directory/"checkpoint_manifest.json"
 p=directory/"predictions.jsonl"
 if m.exists():
  d=json.loads(m.read_text(encoding="utf8"))
  assert d["signature"]==signature,"Dataset remoto de outro experimento"
  assert p.exists() and filehash(p)==d["sha256"]
  remote=load_jsonl(p)
  assert len(remote)==d["count"]
  log("Respostas remotas recuperadas:",len(remote))
 elif p.exists():
  raise RuntimeError("Dataset remoto sem manifesto; nao sobrescrever.")
except Exception as exc:
 msg=str(exc).lower()
 if any(s in msg for s in ("not found","404","does not exist","not exist")):
  log("Dataset remoto ainda nao existe; sera criado.")
 else:raise RuntimeError("Falha na recuperacao remota: "+str(exc)) from exc
local=load_jsonl(PRED)
merged={}
for origin in (remote,local):
 for k,v in validated_rows(origin).items():
  if k in merged:assert merged[k]==v,"Conflito checkpoint local/remoto"
  merged[k]=v
with PRED.open("w",encoding="utf8") as f:
 for k in CASES:
  if k in merged:f.write(json.dumps(merged[k],ensure_ascii=False)+"\n")
DONE=set(merged)
log("RECUPERADOS:",len(DONE),"/",len(CASES))

def persist(stage):
 rr=load_jsonl(PRED);keys=validated_rows(rr)
 assert len(rr)==len(keys)
 # Nenhuma copia do adaptador de 391 MB no checkpoint FREQUENTE.
 for x in UP.iterdir():
  if x.is_file() and x.name.startswith("commit_"):x.unlink()
 shutil.copy2(PRED,UP/"predictions.jsonl")
 shutil.copy2(OUT/"config.json",UP/"config.json")
 marker_name="commit_"+uuid.uuid4().hex+".json"
 marker={"signature":signature,"count":len(rr),"sha256":filehash(PRED),
         "stage":stage,"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
 write_json(UP/"checkpoint_manifest.json",marker)
 write_json(UP/marker_name,marker)
 with zipfile.ZipFile(UP/"checkpoint_recuperacao.zip","w",zipfile.ZIP_DEFLATED) as z:
  for name in ("predictions.jsonl","config.json","checkpoint_manifest.json"):
   z.write(UP/name,name)
 log("BACKUP REMOTO:",stage,len(rr),"/",len(CASES))
 kagglehub.dataset_upload(REMOTE_HANDLE,str(UP),version_notes="P11 4cond "+stage+" "+str(len(rr)))
 success=False
 for attempt in range(15):
  try:
   p=Path(kagglehub.dataset_download(REMOTE_HANDLE,path=marker_name,force_download=True))
   if p.is_dir():p=p/marker_name
   d=json.loads(p.read_text(encoding="utf8"))
   source_preds=Path(kagglehub.dataset_download(REMOTE_HANDLE,path="predictions.jsonl",force_download=True))
   if source_preds.is_dir():source_preds=source_preds/"predictions.jsonl"
   if d==marker and source_preds.exists() and filehash(source_preds)==marker["sha256"]:
    success=True;break
  except Exception:pass
  time.sleep(5)
 if not success:raise RuntimeError("Backup remoto NAO verificado; interrompendo para evitar perda.")
 log("BACKUP CONFIRMADO:",len(rr),"/",len(CASES))
persist("preflight")

# Dependencias e acesso ao Llama.
for mod,pkg in (("bitsandbytes","bitsandbytes"),("peft","peft"),
                ("accelerate","accelerate"),("xgrammar","xgrammar==0.2.9")):
 if importlib.util.find_spec(mod) is None:
  log("Instalando",pkg)
  subprocess.check_call([sys.executable,"-m","pip","install","-q",pkg])
import torch,transformers,xgrammar as xgr
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
from peft import PeftModel
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
assert torch.cuda.is_available(),"Ative GPU T4 no Kaggle"
set_seed(SEED)
TOKEN=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not TOKEN:
 try:
  from kaggle_secrets import UserSecretsClient
  TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
 except Exception:pass
assert TOKEN,"Habilite o secret HF_TOKEN no Kaggle."
log("GPU:",torch.cuda.get_device_name(0))
tok=AutoTokenizer.from_pretrained(BASE,token=TOKEN,use_fast=True)
tok.pad_token=tok.pad_token or tok.eos_token
EOS=[tok.eos_token_id]
eot=tok.convert_tokens_to_ids("<|eot_id|>")
if isinstance(eot,int) and eot>=0 and eot not in EOS:EOS.append(eot)
kw={
 "token":TOKEN,"device_map":{"":0},"low_cpu_mem_usage":True,
 "attn_implementation":"eager",
 "quantization_config":BitsAndBytesConfig(
    load_in_4bit=True,bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True)
}
kw["dtype" if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else "torch_dtype"]=torch.float16
log("Carregando modelo-base (nao faz treinamento)...")
model=AutoModelForCausalLM.from_pretrained(BASE,**kw)
model=PeftModel.from_pretrained(model,str(ADAPTER),adapter_name="P11",is_trainable=False)
model.eval()
VOCAB=model.get_output_embeddings().weight.shape[0]
assert VOCAB>=len(tok)
compiler=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(tok,vocab_size=VOCAB,stop_token_ids=EOS))
# Gramaticas finitas (ate 6 niveis), por aridade e operador existente.
# Nao fixam a resposta esperada do gold.
GRAMS={};COMPILED={}
def make_grammar(task,target=""):
 # Codigo biletteral: exatamente duas letras.
 lines=["leaf ::= [A-Za-z] [A-Za-z]",
        r"han ::= [\u3400-\u9fff\U00020000-\U0002a6df]"]
 group={}
 for n in sorted({a for vals in AR.values() for a in vals}):
  group[n]="op"+str(n)
  ops=sorted(k for k,vals in AR.items() if n in vals)
  lines.append(group[n]+" ::= "+" | ".join(json.dumps(v,ensure_ascii=False) for v in ops))
 for d in range(7):
  child="leaf" if d==0 else "expr"+str(d-1)
  alternatives=["leaf"]
  roots=[]
  for n,rule in group.items():
   form=rule+' "<" '+(' "," '.join([child]*n))+' ">"'
   alternatives.append(form);roots.append(form)
  lines.append("expr"+str(d)+" ::= "+" | ".join(alternatives))
  lines.append("tree"+str(d)+" ::= "+" | ".join(roots))
 if task=="parse":
  root=json.dumps(target+" = ",ensure_ascii=False)+" tree6"
 elif task=="decode":
  root="han"
 elif task=="validity":
  root='"VALID; -" | "INVALID; " tree6'
 else:raise ValueError(task)
 return "root ::= "+root+"\n"+"\n".join(lines)+"\n"
for task in ("parse","decode","validity"):
 for target in (sorted({r["item"] for r in validation if r["task"]=="parse"}) if task=="parse" else [""]):
  key=(task,target)
  grammar=make_grammar(*key)
  COMPILED[key]=compiler.compile_grammar(grammar)
  GRAMS[key]=grammar
# Garantia de que a gramática nao rejeita nenhum dos 200 gabaritos.
for r in validation:
 key=(r["task"],r["item"] if r["task"]=="parse" else "")
 matcher=xgr.GrammarMatcher(COMPILED[key])
 if not (matcher.accept_string(r["response"]) and matcher.is_completed()):
  raise RuntimeError("XGrammar rejeita o gold para "+r["item"]+" "+r["task"]+": "+r["response"])
(OUT/"gramaticas.ebnf.txt").write_text(
 "\n".join("### "+str(key)+"\n"+value for key,value in GRAMS.items()),encoding="utf8")
log("XGrammar: 200 gabaritos confirmados, gramaticas compiladas.")

HAN_RE=re.compile(r"[\u3400-\u9fff\U00020000-\U0002a6df]\Z")
def extract_score(raw,row,hit_limit):
 task=row["task"];target=row["item"];gold=row["response"]
 lines=[v.strip() for v in raw.split("</think>")[-1].splitlines() if v.strip()]
 r={"extracted":"","S":None,"C":None,"J":None,"F":0,"exact":0,
    "D":int(hit_limit),"error_type":"unparsed"}
 if task=="parse":
  cand=next((v for v in lines if re.match(r"^[^=\s]+\s*=\s*\S+",v)),None)
  if not cand:return r
  lhs,expr=(v.strip() for v in cand.split("=",1))
  r["extracted"]=cand
  try:parse_tree(expr)
  except ValueError:r["error_type"]="bad_structure";return r
  r["F"]=int(HAN_RE.fullmatch(lhs) is not None)
  r["C"]=int(lhs==target)
  r["S"]=int(normalize(expr)==normalize(gold.split("=",1)[1]))
  r["exact"]=int(r["S"] and r["C"])
  r["error_type"]="" if r["exact"] else "different_expression_or_char"
 elif task=="decode":
  cand=next((v for v in lines if HAN_RE.fullmatch(v)),None)
  if not cand:return r
  r["extracted"]=cand;r["F"]=1
  r["C"]=int(cand==gold);r["exact"]=r["C"]
  r["error_type"]="" if r["exact"] else "different_character"
 elif task=="validity":
  cand=next((v for v in lines if re.fullmatch(r"(VALID|INVALID)\s*;\s*(.+)",v,re.I)),None)
  if not cand:return r
  label,corr=[v.strip() for v in cand.split(";",1)]
  gold_label,gold_corr=[v.strip() for v in gold.split(";",1)]
  if label.upper() not in ("VALID","INVALID"):return r
  if corr!="-":
   try:parse_tree(corr)
   except ValueError:r["error_type"]="invalid_correction";return r
  r["extracted"]=cand;r["F"]=1
  r["J"]=int(label.upper()==gold_label)
  r["S"]=int(normalize(corr)==normalize(gold_corr))
  r["exact"]=int(r["J"] and r["S"])
  r["error_type"]="" if r["exact"] else "different_judgment_or_correction"
 # Degeneracao: limites, loops repetitivos e copia literal de enunciado.
 r["D"]=int(bool(hit_limit) or
            (len(raw)>80 and any(raw.count(p)>=3 for p in [raw[:20],raw[10:30]])) or
            (len(raw)>90 and row["prompt"] in raw))
 return r

def infer(i,condition):
 row=validation[i]
 trained=condition.startswith("qlora")
 key=(row["task"],row["item"] if row["task"]=="parse" else "")
 chat=tok.apply_chat_template(
 [{"role":"system","content":config["system_prompt"]},
  {"role":"user","content":row["prompt"]}],
 tokenize=False,add_generation_prompt=True)
 ins=tok(chat,return_tensors="pt",add_special_tokens=False).to("cuda:0")
 opts={"do_sample":False,"num_beams":1,"max_new_tokens":MAX_NEW_TOKENS,
       "pad_token_id":tok.eos_token_id,"eos_token_id":EOS,"use_cache":True}
 if condition.endswith("xgrammar"):
  opts["logits_processor"]=[XGrammarProcessor(COMPILED[key])]
 started=time.time()
 with torch.inference_mode():
  if trained:seq=model.generate(**ins,**opts)
  else:
   with model.disable_adapter():seq=model.generate(**ins,**opts)
 gen=seq[0,ins["input_ids"].shape[1]:]
 raw=tok.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)
 hit=bool(gen.numel()>=MAX_NEW_TOKENS and int(gen[-1]) not in EOS)
 record={"signature":signature,"index":i,"condition":condition,
         "task":row["task"],"item":row["item"],"prompt":row["prompt"],
         "gold":row["response"],"raw_output":raw,"n_tokens":int(gen.numel()),
         "hit_limit":hit,"time_s":round(time.time()-started,2)}
 record.update(extract_score(raw,row,hit))
 del seq,gen,ins
 return record

def wilson(k,n):
 if n==0:return [None,None]
 z=1.96;p=k/n;d=1+z*z/n
 mid=(p+z*z/(2*n))/d
 delta=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/d
 return [round(max(0,mid-delta),6),round(min(1,mid+delta),6)]

def exact_mcnemar(a,b):
 # b,c: discordants (A correct B wrong, A wrong B correct).
 badA=sum(int(x["exact"]==1 and y["exact"]==0) for x,y in zip(a,b))
 badB=sum(int(x["exact"]==0 and y["exact"]==1) for x,y in zip(a,b))
 n=badA+badB
 p=min(1.,2*sum(math.comb(n,j)*(0.5**n) for j in range(min(badA,badB)+1))) if n else 1.
 return {"A_only":badA,"B_only":badB,"p_exact":p}

def produce_summary():
 allr=load_jsonl(PRED);lookup=validated_rows(allr)
 summary={"run":"P11_SWPC_06122026_AVALIACAO_4",
          "status":"EXPLORATORIO_NAO_T1_T5",
          "n_expected":len(CASES),"n_completed":len(allr),
          "by_condition":{},"paired_mcnemar":{},"majority_validity_baseline":None}
 valids=[r for r in validation if r["task"]=="validity"]
 labels=Counter(q["response"].split(";",1)[0] for q in valids)
 summary["majority_validity_baseline"]={"labels":dict(labels),"n":len(valids),"accuracy":max(labels.values())/len(valids)}
 for cond in CONDITIONS:
  rs=[lookup[(i,cond)] for i in range(len(validation)) if (i,cond) in lookup]
  k=sum(r["exact"] for r in rs)
  info={"correct":k,"n":len(rs),"accuracy":k/len(rs) if rs else None,
        "wilson_95":wilson(k,len(rs)),"by_task":{},
        "F_n":sum(r["F"] for r in rs),
        "D_n":sum(r["D"] for r in rs)}
  for task in ("parse","decode","validity"):
   tt=[r for r in rs if r["task"]==task]
   ok=sum(r["exact"] for r in tt)
   info["by_task"][task]={"correct":ok,"n":len(tt),
                         "accuracy":ok/len(tt) if tt else None,
                         "wilson_95":wilson(ok,len(tt)),
                         "S_n":sum(r["S"] for r in tt if r["S"] is not None),
                         "C_n":sum(r["C"] for r in tt if r["C"] is not None),
                         "J_n":sum(r["J"] for r in tt if r["J"] is not None),
                         "F_n":sum(r["F"] for r in tt),
                         "D_n":sum(r["D"] for r in tt)}
  summary["by_condition"][cond]=info
 for a,b in (("base_free","qlora_free"),("base_xgrammar","qlora_xgrammar"),
             ("base_free","base_xgrammar"),("qlora_free","qlora_xgrammar")):
  paired=[(lookup[(i,a)],lookup[(i,b)]) for i in range(len(validation))
          if (i,a) in lookup and (i,b) in lookup]
  if paired:
   aa,bb=zip(*paired)
   summary["paired_mcnemar"][a+"__vs__"+b]={"n":len(paired),**exact_mcnemar(aa,bb)}
 write_json(OUT/"scores.json",summary)
 with (OUT/"comparacao_por_item.csv").open("w",encoding="utf-8-sig",newline="") as f:
  w=csv.DictWriter(f,fieldnames=["index","condition","task","item","gold",
                 "extracted","exact","S","C","J","F","D","n_tokens","hit_limit"])
  w.writeheader()
  for row in allr:w.writerow({k:row.get(k) for k in w.fieldnames})
 return summary

def package(summary):
 tmp=FINAL.with_suffix(".zip.tmp")
 # ZIP original ja e comprimido; STORED preserva bytes, facilita reuso.
 with zipfile.ZipFile(tmp,"w",allowZip64=True) as z:
  z.write(ORIGINAL,"P11_MODELO_ORIGINAL/P11_06122026_RESULTADO_COMPLETO.zip",
          compress_type=zipfile.ZIP_STORED)
  for name in ("predictions.jsonl","scores.json","comparacao_por_item.csv",
               "config.json","LEIA_PRIMEIRO.md","gramaticas.ebnf.txt"):
   p=OUT/name
   if p.exists():z.write(p,"P11_COMPARATIVO/"+name,compress_type=zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(tmp) as z:
  if z.testzip() is not None:raise RuntimeError("ZIP comparativo corrompido")
  assert "P11_COMPARATIVO/scores.json" in z.namelist()
 os.replace(tmp,FINAL)
 return FINAL

# Iniciar: quatro condicoes, salvando a cada 20 inferencias.
log("COMECANDO INFERENCIAS:",len(DONE),"/",len(CASES),"ja concluidas")
try:
 for idx,cond in CASES:
  if (idx,cond) in DONE:continue
  row=infer(idx,cond)
  with PRED.open("a",encoding="utf8") as f:
   f.write(json.dumps(row,ensure_ascii=False)+"\n")
   f.flush();os.fsync(f.fileno())
  DONE.add((idx,cond))
  if len(DONE)%SAVE_EVERY==0:
   summary=produce_summary()
   persist("andamento")
   log("AVALIACAO:",len(DONE),"/",len(CASES),
       "ultimos:",cond,idx,"acerto:",row["exact"])
except Exception as e:
  log("ERRO:",type(e).__name__,str(e)[:500])
  produce_summary()
  try:persist("interrompido")
  except Exception as be:log("FALHA NO BACKUP:",repr(be))
  raise
except KeyboardInterrupt:
 log("INTERROMPIDO pelo usuario; resultados permanecem em",PRED)
 try:persist("interrompido")
 except Exception as be:log("FALHA NO BACKUP:",repr(be))
 raise

assert len(DONE)==len(CASES),"Contagem de resultados incompleta"
summary=produce_summary()
persist("completo")
package(summary)
log("CONCLUIDO: P11 comparativo 800/800")
for cond,v in summary["by_condition"].items():
 log(cond,":",v["correct"],"/",v["n"],"| validade sintatica",v["F_n"],"/",v["n"])
log("PACOTE FINAL:",FINAL)
log("SHA256:",filehash(FINAL))
log("BACKUP REMOTO DAS RESPOSTAS:", "https://www.kaggle.com/datasets/"+REMOTE_HANDLE)
log("BAIXE O PACOTE COMPLETO APOS CONCLUIDO.")
