# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 53

# -*- coding: utf-8 -*-
# P12 SWPC-BNF INVERSO | REVISAO 06/12/2026
# COMPARATIVO: Llama base, base+XGrammar, P12 QLoRA, P12 QLoRA+XGrammar.
# NENHUM TREINAMENTO: somente 4 x 200 inferencias = 800 respostas.
# 100 alvos chineses distintos, cada qual com duas formulacoes (form 0, form 1).
# Avaliacao EXPLORATORIA, nao T1-T5 oficial.
import os, sys, gc, re, io, json, csv, uuid, time, shutil, zipfile, hashlib
import importlib.util, subprocess, inspect, math, unicodedata, random
from collections import Counter
from pathlib import Path

BASE="meta-llama/Meta-Llama-3-8B-Instruct"
REVISION="06122026"
EXPECTED_XLSX_SHA="bdef5a08212bc7e4b30c099eeab6b960e968fd653c2f47622148ee8c0c3522fa"
EXPECTED_VAL_SHA="0c5011fee27a72259877079f093638926777f1dff089e8dd8899779b8f187ef6"
CONDITIONS=("base_free","base_xgrammar","qlora_free","qlora_xgrammar")
MAX_NEW_TOKENS=512
SAVE_EVERY=20
SEED=20261206
REMOTE_SOURCE="gabrielgasg/p12-swpc-06122026-backups"
REMOTE_HANDLE="gabrielgasg/p12-swpc-06122026-avaliacao4"
OUT=Path("/kaggle/working/P12_SWPC_06122026_AVALIACAO_4")
UP=Path("/kaggle/working/P12_SWPC_06122026_BACKUP_REMOTO_AVALIACAO")
FINAL=Path("/kaggle/working/P12_SWPC_06122026_COMPARATIVO_COMPLETO.zip")
PRED=OUT/"predictions.jsonl"
ORIGINAL=OUT/"P12_06122026_RESULTADO_COMPLETO.zip"
ADAPTER=OUT/"adapter_final"
for p in (OUT,UP,ADAPTER):p.mkdir(parents=True,exist_ok=True)

def log(*xs):print("[P12 COMPARATIVO]",*xs,flush=True)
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
 if member not in z.namelist():raise RuntimeError("ZIP P12 incompleto: "+member)
 return z.read(member)

def check_source(path,extract=False):
 """Retorna hash do adaptador, 200 casos e dados para conferencia.
 Impede carregar o P12 antigo (05/12) ou qualquer arquivo P11 por engano.
 """
 with zipfile.ZipFile(path) as z:
  if z.testzip():raise RuntimeError("ZIP do P12 corrompido: "+str(path))
  manifest=json.loads(safe_zip_member(z,"manifest.json"))
  if manifest.get("xlsx_sha256")!=EXPECTED_XLSX_SHA:
   raise RuntimeError("Este nao e o P12 revisado de 06/12/2026: "+str(path))
  if manifest.get("base_model",BASE)!=BASE:
   raise RuntimeError("Modelo base inesperado no manifesto P12")
  if manifest.get("run","").upper().startswith("P11"):
   raise RuntimeError("ZIP pertence ao P11, nao ao P12")
  possible_val=("data/P12/val.jsonl","data/val.jsonl")
  val_key=next((n for n in possible_val if n in z.namelist()),None)
  if val_key is None:raise RuntimeError("P12 sem data/P12/val.jsonl")
  val=safe_zip_member(z,val_key)
  if digest(val)!=EXPECTED_VAL_SHA:
   raise RuntimeError("Validação P12 não corresponde à base auditada 06/12")
  rows=[json.loads(line) for line in val.decode("utf8").splitlines() if line.strip()]
  if len(rows)!=200 or len({r["item"] for r in rows})!=100:
   raise RuntimeError("P12: eram esperados 100 caracteres e 200 instrucoes de validacao")
  if Counter(r["form"] for r in rows)!={0:100,1:100}:
   raise RuntimeError("P12: a divisao em duas formulacoes foi alterada")
  if any(r.get("task")!="inverse_decode" or r["response"]!=r["item"]
         or r["expr"] not in r["prompt"] for r in rows):
   raise RuntimeError("P12: prompt, tarefa ou gold incoerente")
  adapter_bytes=safe_zip_member(z,"adapter_final/adapter_model.safetensors")
  adapter_hash=digest(adapter_bytes)
  if not adapter_bytes or len(adapter_bytes)<1000000:
   raise RuntimeError("Adaptador P12 faltando ou incompleto")
  if extract:
   for entry in z.namelist():
    if entry.startswith("adapter_final/") and not entry.endswith("/"):
     dest=OUT/entry
     if not dest.resolve().is_relative_to(ADAPTER.resolve()):
      raise RuntimeError("Caminho inseguro no ZIP")
     dest.parent.mkdir(parents=True,exist_ok=True)
     with z.open(entry) as fi,open(dest,"wb") as fo:shutil.copyfileobj(fi,fo)
   if not (ADAPTER/"adapter_config.json").is_file():
    raise RuntimeError("Adaptador P12 nao inclui adapter_config.json")
 return manifest,rows,adapter_hash

def locate_source():
 # Procura o ZIP do P12 revisado, seja por nome completo ou nome do backup.
 for root in (Path("/kaggle/input"),Path("/kaggle/working")):
  if not root.exists():continue
  for p in root.rglob("*.zip"):
   if p.resolve() in (FINAL.resolve(),ORIGINAL.resolve()):continue
   if p.name not in ("P12_06122026_RESULTADO_COMPLETO.zip","resultado_completo.zip"):
    continue
   try:
    check_source(p)
    return p
   except (OSError,zipfile.BadZipFile,RuntimeError,KeyError):
    continue
 return None

source=locate_source()
if source is None:
 log("Arquivo P12 revisado ausente em Add Input. Tentando o backup privado Kaggle...")
 import kagglehub
 for member in ("resultado_completo.zip","P12_06122026_RESULTADO_COMPLETO.zip"):
  try:
   downloaded=Path(kagglehub.dataset_download(REMOTE_SOURCE,path=member))
   if downloaded.is_dir():downloaded=downloaded/member
   check_source(downloaded)
   source=downloaded
   break
  except Exception as e:
   log("Falha ao localizar fonte remota:",str(e)[:180])
if source is None:
 raise FileNotFoundError(
  "Adicione em Add Input um Dataset com o ZIP P12_06122026_RESULTADO_COMPLETO.zip "
  "OU o dataset privado gabrielgasg/p12-swpc-06122026-backups com resultado_completo.zip. "
  "O ZIP de 05/12 nao serve. NENHUM TREINAMENTO foi iniciado."
 )

log("PACOTE P12 REVISADO LOCALIZADO:",source)
manifest,validation,adapter_sha=check_source(source,extract=True)
if not ORIGINAL.exists() or filehash(ORIGINAL)!=filehash(source):
 shutil.copy2(source,ORIGINAL)
if filehash(ORIGINAL)!=filehash(source):
 raise RuntimeError("Erro ao preservar o ZIP original P12")
log("Adaptador SHA256:",adapter_sha)
log("Validacao: 100 caracteres distintos, 200 instrucoes (100 por formulacao)")
signature=digest(json.dumps({
 "base":BASE,"revision":REVISION,"adapter_sha":adapter_sha,
 "val_sha":EXPECTED_VAL_SHA,"conditions":CONDITIONS,"seed":SEED,
 "max_new_tokens":MAX_NEW_TOKENS,"protocol":"exploratorio_P12_06dez_v1",
},sort_keys=True).encode())
config={
 "signature":signature,"model_base":BASE,"source_revision":REVISION,
 "source_xlsx_sha256":EXPECTED_XLSX_SHA,"source_validation_sha256":EXPECTED_VAL_SHA,
 "adapter_model_sha256":adapter_sha,"conditions":list(CONDITIONS),
 "n_characters":100,"n_validation_instructions":200,
 "n_expected_predictions":800,"temperature":0,"do_sample":False,
 "seed":SEED,"max_new_tokens":MAX_NEW_TOKENS,
 "system_prompt":("You decode SWPC-BNF structural expressions written with official "
                  "two-letter component codes. Reply with exactly one Chinese character. Do not explain."),
 "status":"EXPLORATORIO_NAO_T1_T5",
 "primary_subset":"form_0: 100 caracteres, igual a avaliacao diagnostica anterior do P12",
 "secondary_subset":"form_1: outras 100 instrucoes com os mesmos 100 caracteres",
 "xgrammar_rule":"Um unico caractere CJK BMP, sem lista de respostas codificada na gramatica.",
 "remote_dataset":REMOTE_HANDLE
}
write_json(OUT/"config.json",config)
(OUT/"LEIA_PRIMEIRO.md").write_text(
 "# P12 SWPC-BNF inverso — 4 condicoes, dados de 06/12\n\n"
 "Nao realiza treinamento. Compara 4 condicoes sobre 100 caracteres de validacao, "
 "em duas formulacoes (200 instrucoes × 4 = 800 respostas).\n\n"
 "base_free, base_xgrammar, qlora_free, qlora_xgrammar.\n"
 "O XGrammar obriga apenas UM caractere chines na saida; nao indica qual e o correto.\n"
 "Os 100 casos da formulacao 0 sao registrados separadamente e permitem comparacao "
 "com a avaliacao diagnostica anterior do P12.\n\n"
 "Este experimento e EXPLORATORIO, nao substitui T1–T5 do professor.\n"
 "O ZIP original P12 (treino, dados, pesos do adaptador, checkpoint e avaliacao) "
 "segue preservado integralmente como subarquivo.\n"
 "Os pesos da Llama original NAO sao incorporados (identificador no config.json).\n",
 encoding="utf8")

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
 kagglehub.dataset_upload(REMOTE_HANDLE,str(UP),version_notes="P12 4cond "+stage+" "+str(len(rr)))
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
model=PeftModel.from_pretrained(model,str(ADAPTER),adapter_name="P12",is_trainable=False)
model.eval()
VOCAB=model.get_output_embeddings().weight.shape[0]
assert VOCAB>=len(tok)
compiler=xgr.GrammarCompiler(
    xgr.TokenizerInfo.from_huggingface(tok,vocab_size=VOCAB,stop_token_ids=EOS)
)
# A gramática impõe somente um caractere CJK. Não contém a lista de respostas.
GRAMMAR=r"root ::= [\u3400-\u9fff]"
COMPILED=compiler.compile_grammar(GRAMMAR)
for row in validation:
    matcher=xgr.GrammarMatcher(COMPILED)
    if not(matcher.accept_string(row["response"]) and matcher.is_completed()):
        raise RuntimeError("XGrammar rejeitou o gabarito: "+row["item"])
(OUT/"gramatica_xgrammar.ebnf").write_text(GRAMMAR+"\\n",encoding="utf8")
log("XGrammar compilado e validado em todos os 200 gabaritos P12.")


HAN_RE=re.compile(r"[\u3400-\u9fff]\Z")
def extract_score(raw,row,hit_limit):
 # Primeira linha apos </think>; nao procurar gabaritos ou "consertar" saidas.
 content=raw.split("</think>")[-1]
 lines=[line.strip() for line in content.splitlines() if line.strip()]
 first=lines[0] if lines else ""
 valid=bool(HAN_RE.fullmatch(first))
 exact=int(valid and first==row["response"])
 degenerate=(bool(hit_limit) or
             (len(raw)>80 and any(raw.count(p)>=3 for p in (raw[:20],raw[10:30]))) or
             (len(raw)>90 and row["prompt"] in raw))
 return {"extracted":first,"S":None,"C":exact,"J":None,
         "F":int(valid),"exact":exact,"D":int(degenerate),
         "error_type":"" if exact else ("wrong_character" if valid else "bad_format")}


def infer(i,condition):
 row=validation[i]
 trained=condition.startswith("qlora")
 chat=tok.apply_chat_template(
 [{"role":"system","content":config["system_prompt"]},
  {"role":"user","content":row["prompt"]}],
 tokenize=False,add_generation_prompt=True)
 ins=tok(chat,return_tensors="pt",add_special_tokens=False).to("cuda:0")
 opts={"do_sample":False,"num_beams":1,"max_new_tokens":MAX_NEW_TOKENS,
       "pad_token_id":tok.eos_token_id,"eos_token_id":EOS,"use_cache":True}
 if condition.endswith("xgrammar"):
  opts["logits_processor"]=[XGrammarProcessor(COMPILED)]
 started=time.time()
 with torch.inference_mode():
  if trained:seq=model.generate(**ins,**opts)
  else:
   with model.disable_adapter():seq=model.generate(**ins,**opts)
 gen=seq[0,ins["input_ids"].shape[1]:]
 raw=tok.decode(gen,skip_special_tokens=True,clean_up_tokenization_spaces=False)
 hit=bool(gen.numel()>=MAX_NEW_TOKENS and int(gen[-1]) not in EOS)
 record={"signature":signature,"index":i,"condition":condition,
         "task":row["task"],"item":row["item"],"form":row["form"],"expr":row["expr"],"prompt":row["prompt"],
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
 allr=load_jsonl(PRED)
 look=validated_rows(allr)
 summary={"run":"P12_SWPC_06122026_AVALIACAO_4",
          "status":"EXPLORATORIO_NAO_T1_T5",
          "n_targets":100,"n_validation_prompts":200,
          "n_expected":len(CASES),"n_completed":len(allr),
          "by_condition":{},"paired_mcnemar":{},
          "notes":["Formas 0 e 1 compartilham os mesmos 100 caracteres; "
                   "nao tratar 200 inferencias como 200 caracteres independentes.",
                   "XGrammar restringe somente o formato de UM caractere; "
                   "nao verifica correspondencia semantica entre expressao e caractere."]}
 for cond in CONDITIONS:
  rr=[look[(i,cond)] for i in range(len(validation)) if (i,cond) in look]
  k=sum(r["exact"] for r in rr)
  res={"correct":k,"n":len(rr),"accuracy":k/len(rr) if rr else None,
       "wilson_95":wilson(k,len(rr)),
       "F_n":sum(r["F"] for r in rr),"D_n":sum(r["D"] for r in rr),
       "distinct_outputs":len({r["extracted"] for r in rr}),
       "by_form":{}}
  for form in (0,1):
   sub=[r for r in rr if r["form"]==form]
   kk=sum(r["exact"] for r in sub)
   res["by_form"][str(form)]={"correct":kk,"n":len(sub),
      "accuracy":kk/len(sub) if sub else None,
      "wilson_95":wilson(kk,len(sub)),
      "F_n":sum(r["F"] for r in sub),"D_n":sum(r["D"] for r in sub),
      "distinct_outputs":len({r["extracted"] for r in sub})}
  by_target={}
  for r in rr:
   by_target.setdefault(r["item"],{})[r["form"]]=r
  complete=[v for v in by_target.values() if set(v)=={0,1}]
  res["n_target_pairs_complete"]=len(complete)
  res["consistent_answer_n"]=sum(v[0]["extracted"]==v[1]["extracted"] for v in complete)
  res["correct_both_phrasings_n"]=sum(v[0]["exact"] and v[1]["exact"] for v in complete)
  summary["by_condition"][cond]=res
 # McNemar exato nas mesmas instrucoes (comparacoes pareadas).
 for a,b in (("base_free","qlora_free"),("base_xgrammar","qlora_xgrammar"),
             ("base_free","base_xgrammar"),("qlora_free","qlora_xgrammar")):
  paired=[(look[(i,a)],look[(i,b)]) for i in range(len(validation))
          if (i,a) in look and (i,b) in look]
  if paired:
   aa,bb=zip(*paired)
   summary["paired_mcnemar"][a+"__vs__"+b]={"n":len(paired),**exact_mcnemar(aa,bb)}
 # Resultado pareado com independencia por alvo no subconjunto form=0.
 summary["form0_paired_mcnemar"]={}
 for a,b in (("base_free","qlora_free"),("base_xgrammar","qlora_xgrammar"),
             ("base_free","base_xgrammar"),("qlora_free","qlora_xgrammar")):
  ii=[i for i,r in enumerate(validation) if r["form"]==0]
  paired=[(look[(i,a)],look[(i,b)]) for i in ii if (i,a) in look and (i,b) in look]
  if paired:
   aa,bb=zip(*paired)
   summary["form0_paired_mcnemar"][a+"__vs__"+b]={"n":len(paired),**exact_mcnemar(aa,bb)}
 write_json(OUT/"scores.json",summary)
 with (OUT/"comparacao_por_item.csv").open("w",encoding="utf-8-sig",newline="") as f:
  fieldnames=["index","condition","task","item","form","expr","gold",
              "extracted","exact","C","F","D","n_tokens","hit_limit"]
  w=csv.DictWriter(f,fieldnames=fieldnames)
  w.writeheader()
  for row in allr:w.writerow({key:row.get(key) for key in fieldnames})
 return summary

def package(summary):
 tmp=FINAL.with_suffix(".zip.tmp")
 with zipfile.ZipFile(tmp,"w",allowZip64=True) as z:
  z.write(ORIGINAL,"P12_MODELO_ORIGINAL/P12_06122026_RESULTADO_COMPLETO.zip",
          compress_type=zipfile.ZIP_STORED)
  for name in ("predictions.jsonl","scores.json","comparacao_por_item.csv",
               "config.json","LEIA_PRIMEIRO.md","gramatica_xgrammar.ebnf"):
   p=OUT/name
   if p.exists():z.write(p,"P12_COMPARATIVO/"+name,compress_type=zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(tmp) as z:
  if z.testzip() is not None:raise RuntimeError("ZIP comparativo corrompido")
  if "P12_COMPARATIVO/scores.json" not in z.namelist():
   raise RuntimeError("ZIP sem pontuacoes")
 os.replace(tmp,FINAL)
 return FINAL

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
   current=produce_summary()
   persist("andamento")
   log("AVALIACAO:",len(DONE),"/",len(CASES),
       "ultima:",cond,idx,"acerto:",row["exact"])
except Exception as e:
 log("ERRO:",type(e).__name__,str(e)[:500])
 produce_summary()
 try:persist("interrompido")
 except Exception as be:log("FALHA NO BACKUP:",repr(be))
 raise
except KeyboardInterrupt:
 log("INTERROMPIDO pelo usuario; resultados locais em",PRED)
 try:persist("interrompido")
 except Exception as be:log("FALHA NO BACKUP:",repr(be))
 raise

assert len(DONE)==len(CASES),"Contagem de resultados incompleta"
scores=produce_summary()
persist("completo")
package(scores)
log("CONCLUIDO: P12 comparativo 800/800")
for cond,v in scores["by_condition"].items():
 log(cond,":",v["correct"],"/",v["n"],
     "| form0:",v["by_form"]["0"]["correct"],"/",v["by_form"]["0"]["n"],
     "| formato valido:",v["F_n"],"/",v["n"])
log("PACOTE FINAL:",FINAL)
log("SHA256:",filehash(FINAL))
log("BACKUP REMOTO DAS RESPOSTAS:","https://www.kaggle.com/datasets/"+REMOTE_HANDLE)
log("BAIXE O PACOTE COMPLETO APOS CONCLUIDO.")
