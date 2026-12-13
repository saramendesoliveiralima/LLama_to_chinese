# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 54

# -*- coding: utf-8 -*-
# P09 / SWWC-BNF — AVALIACAO COMPARATIVA DAS QUATRO CONDICOES
# Base original, base+XGrammar, QLoRA P09, QLoRA+XGrammar.
# 200 instrucoes de validacao x 4 = 800 inferencias. SEM TREINAMENTO.
# P09 base professor: OUTRA avaliacao exploratoria (42 itens) preservada no pacote.
# Requer Kaggle GPU Tesla T4, Internet, secret HF_TOKEN, e:
# Add Input: gabrielgasg/p09-swwc-auditoria-completa (aceita ZIP aberto em dois niveis)
import os,sys,gc,re,io,json,csv,uuid,time,shutil,zipfile,hashlib
import importlib.util,subprocess,inspect,math,unicodedata
from pathlib import Path
from collections import Counter,defaultdict

BASE="meta-llama/Meta-Llama-3-8B-Instruct"
EXPECTED_SOURCE_SHA="64fa0208874256acd7a945f6bf3641609e49f2953485099d8d69aeba84dc910b"
EXPECTED_TRAIN_SHA="33ebd066e4b777b4c2f08c7414b4e522daa6be20a8a7578c6e2b78022240c0aa"
EXPECTED_VAL_SHA="fecd7e4b2b24ab4bf6090e660498f61a60a62eba632f93045c16441aaa81b451"
EXPECTED_ADAPTER_SHA="03b8c1f66bf197b839152463228ff9f4a00d5b58ec8b9d4aaa40507508b793ce"
CONDITIONS=("base_free","base_xgrammar","qlora_free","qlora_xgrammar")
MAX_NEW_TOKENS=512
SAVE_EVERY=20
SEED=20261206
REMOTE_HANDLE="gabrielgasg/p09-swwc-06122026-avaliacao4"
OUT=Path("/kaggle/working/P09_SWWC_06122026_AVALIACAO_4")
UP=Path("/kaggle/working/P09_SWWC_06122026_BACKUP_REMOTO_AVALIACAO")
FINAL=Path("/kaggle/working/P09_SWWC_06122026_COMPARATIVO_COMPLETO.zip")
PRED=OUT/"predictions.jsonl"
ORIGINAL=OUT/"P09_SWWC_AUDITORIA_COMPLETA.zip"
ADAPTER=OUT/"adapter_final"
for p in (OUT,UP,ADAPTER):p.mkdir(parents=True,exist_ok=True)

def log(*xs):print("[P09 COMPARATIVO]",*xs,flush=True)
def digest(b):return hashlib.sha256(b).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with open(p,"rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
 return h.hexdigest()
def write_json(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+".tmp")
 tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf8")
 os.replace(tmp,p)
def load_jsonl(p):
 if not Path(p).exists():return []
 return [json.loads(x) for x in Path(p).read_text(encoding="utf8").splitlines() if x.strip()]


def locate_source():
 # Suporta 3 formas: ZIP integral, ZIP externo aberto, ambos os ZIPs abertos.
 # Quando aberto, reconstrui em /kaggle/working e valida cada byte contra SHA-256.
 roots=(Path("/kaggle/input"), Path("/kaggle/working"))
 required=(
   "P09_DADOS/train_instrucoes.jsonl",
   "P09_DADOS/val_instrucoes.jsonl",
   "P09_AVALIACAO/predictions_P09_SWWC.jsonl",
 )
 # Caso 1: Kaggle manteve o ZIP intacto.
 for root in roots:
  if not root.exists(): continue
  for f in root.rglob("P09_SWWC_AUDITORIA_COMPLETA.zip"):
   if f==ORIGINAL or not f.is_file():continue
   if filehash(f)!=EXPECTED_SOURCE_SHA: continue
   with zipfile.ZipFile(f) as z:
    if z.testzip() is None and all(n in z.namelist() for n in
        ("P09_MODELO/XS_BNF_P09_SWWC.zip", *required)):
     return f

 # Caso 2/3: Kaggle abriu um ou os DOIS ZIPs aninhados.
 for root in roots:
  if not root.exists():continue
  for mpath in root.rglob("INTEGRIDADE.json"):
   base=mpath.parent
   if not all((base/n).is_file() for n in required):continue
   log("PACOTE EXTRAIDO LOCALIZADO:",base)
   manifest=json.loads(mpath.read_text(encoding="utf-8"))
   if manifest.get("experiment")!="P09 — SWWC-BNF":
    raise RuntimeError("Manifesto de outro experimento: "+str(base))
   checks=manifest["bundled_data_sha256"]
   # Os dados e gabaritos devem permanecer exatamente identicos ao upload original.
   for name,expected_hash in checks.items():
    path=base/name
    if not path.is_file() or filehash(path)!=expected_hash:
     raise RuntimeError("SHA-256 incorreto ou arquivo faltando: "+str(path))
   code=base/"P09_CODIGO/_P09_SWWC_KAGGLE_CELULA.py"
   assert code.is_file() and filehash(code)==manifest["source_files"]["_P09_SWWC_KAGGLE_CELULA.py"]
   assert (base/"LEIA_PRIMEIRO.txt").is_file()
   full_model_zip=base/"P09_MODELO/XS_BNF_P09_SWWC.zip"
   if full_model_zip.is_file():
    # O ZIP interno sobreviveu.
    assert filehash(full_model_zip)==manifest["source_files"]["XS_BNF_P09_SWWC.zip"]
    with zipfile.ZipFile(full_model_zip) as z:
     assert z.testzip() is None
   else:
    # O Kaggle extraiu o ZIP interno: verificar os 12 arquivos do modelo.
    inner_hashes={
   "XS_BNF_P09_SWWC/adapter_final/README.md": "10a51cb888c9114218da27d9bea60aa1a0b20ae479486240dc2b4f64ee15fcca",
   "XS_BNF_P09_SWWC/adapter_final/adapter_config.json": "56e0b552bb24ec318c17f1c8a9fa5937d70a29c1d36d03ac75bf686bb8698c10",
   "XS_BNF_P09_SWWC/adapter_final/adapter_model.safetensors": "03b8c1f66bf197b839152463228ff9f4a00d5b58ec8b9d4aaa40507508b793ce",
   "XS_BNF_P09_SWWC/adapter_final/chat_template.jinja": "ba03a121d097859c7b5b9cd03af99aafe95275210d2876f642ad9929a150f122",
   "XS_BNF_P09_SWWC/adapter_final/tokenizer.json": "3c5cf44023714fb39b05e71e425f8d7b92805ff73f7988b083b8c87f0bf87393",
   "XS_BNF_P09_SWWC/adapter_final/tokenizer_config.json": "aeff53f41ee6d8c8314f9a9c8d064aa2dbf5f65509df76ac8db96070eb460ef4",
   "XS_BNF_P09_SWWC/manifesto_original.json": "262e60bcfd5045855c061ede0d65355b118e63f56c71fdd6934cc97a53b1ab61",
   "XS_BNF_P09_SWWC/metricas.json": "f53e2fc9dd2411bfc2060b4235469d9d81b65477638ab800ddce03f143becad1",
   "XS_BNF_P09_SWWC/nota_metodologica_artigo.md": "9c9b507e7af6c6d89df1c23e909b935882022ae801bc22cadae735b678b58b86",
   "XS_BNF_P09_SWWC/progresso.json": "df417532946504609dcdd3c6a96db541ec258b66944b64ab56e3c233bac516e4",
   "XS_BNF_P09_SWWC/treino_sha256.txt": "56a623d463b986e768ac69895dffcfe822262b96deced886058e715cb2e5e84a",
   "XS_BNF_P09_SWWC/val_sha256.txt": "f2265d249335b6a5ced8cfbc49f70045bab8399ff290c9737048d5eca29ac9df"
}
    inner_base=base/"P09_MODELO/XS_BNF_P09_SWWC"
    for member,expected_hash in inner_hashes.items():
     f=inner_base/member
     if not f.is_file() or filehash(f)!=expected_hash:
      raise RuntimeError("Arquivo interno P09 incorreto ou ausente: "+str(f))
    full_model_zip=OUT/"P09_MODELO_INTERNO_RECONSTRUIDO.zip"
    tmp=full_model_zip.with_name(full_model_zip.name+".tmp")
    with zipfile.ZipFile(tmp,"w",allowZip64=True) as z:
     for member in sorted(inner_hashes):
      f=inner_base/member
      mode=zipfile.ZIP_STORED if f.suffix==".safetensors" else zipfile.ZIP_DEFLATED
      z.write(f,member,compress_type=mode)
    with zipfile.ZipFile(tmp) as z:
     assert z.testzip() is None and set(z.namelist())==set(inner_hashes)
     for member,expected_hash in inner_hashes.items():
      if digest(z.read(member))!=expected_hash:
       raise RuntimeError("Reconstrucao corrompida: "+member)
    os.replace(tmp,full_model_zip)
    log("ZIP INTERNO RECONSTRUIDO com hashes individuais validados:",full_model_zip)

   # Gerar ZIP externo equivalente em CONTEUDO (bytes podem diferir em metadata).
   rebuilt=OUT/"P09_FONTE_RECONSTRUIDA_VALIDADA.zip"
   tmp=rebuilt.with_name(rebuilt.name+".tmp")
   with zipfile.ZipFile(tmp,"w",allowZip64=True) as z:
    z.write(full_model_zip,"P09_MODELO/XS_BNF_P09_SWWC.zip",
            compress_type=zipfile.ZIP_STORED)
    for name in sorted(checks):
     z.write(base/name,name,compress_type=zipfile.ZIP_DEFLATED)
    z.write(code,"P09_CODIGO/_P09_SWWC_KAGGLE_CELULA.py",
            compress_type=zipfile.ZIP_DEFLATED)
    for name in ("INTEGRIDADE.json","LEIA_PRIMEIRO.txt"):
     z.write(base/name,name,compress_type=zipfile.ZIP_DEFLATED)
   with zipfile.ZipFile(tmp) as z:
    if z.testzip() is not None: raise RuntimeError("ZIP externo reconstruido corrompido")
    assert z.read("P09_DADOS/train_instrucoes.jsonl") == (base/required[0]).read_bytes()
    assert z.read("P09_DADOS/val_instrucoes.jsonl") == (base/required[1]).read_bytes()
    with zipfile.ZipFile(io.BytesIO(z.read("P09_MODELO/XS_BNF_P09_SWWC.zip"))) as inner:
     assert digest(inner.read("XS_BNF_P09_SWWC/adapter_final/adapter_model.safetensors"))==EXPECTED_ADAPTER_SHA
   os.replace(tmp,rebuilt)
   log("PACOTE INTEGRAL RECONSTRUIDO; hashes dos dados e do adaptador OK:",rebuilt)
   return rebuilt

 raise FileNotFoundError(
  "Dataset P09 nao foi encontrado em /kaggle/input. "
  "Vincule gabrielgasg/p09-swwc-auditoria-completa em Add Input.")

source=locate_source()
source_sha=filehash(source)
log("PACOTE P09 ENCONTRADO:",source)
log("SHA-256 do pacote de entrada:",source_sha)
with zipfile.ZipFile(source) as z:
 assert z.testzip() is None,"ZIP da auditoria P09 corrompido"
 train_bytes=z.read("P09_DADOS/train_instrucoes.jsonl")
 val_bytes=z.read("P09_DADOS/val_instrucoes.jsonl")
 assert digest(train_bytes)==EXPECTED_TRAIN_SHA,"Treinamento diferente da versao auditada"
 assert digest(val_bytes)==EXPECTED_VAL_SHA,"Validacao diferente da versao auditada"
 training=[json.loads(x) for x in train_bytes.decode("utf8").splitlines() if x.strip()]
 validation=[json.loads(x) for x in val_bytes.decode("utf8").splitlines() if x.strip()]
 train_gold=[json.loads(x) for x in z.read("P09_DADOS/train_gold.jsonl").decode("utf8").splitlines() if x.strip()]
 val_gold=[json.loads(x) for x in z.read("P09_DADOS/val_gold.jsonl").decode("utf8").splitlines() if x.strip()]
 assert len(training)==2000 and len(validation)==200
 assert len(train_gold)==1000 and len(val_gold)==100
 assert len({r["item"] for r in training})==1000
 assert len({r["item"] for r in validation})==100
 assert not ({r["item"] for r in training}&{r["item"] for r in validation})
 assert Counter(r["task"] for r in validation)=={"parse":100,"decode":51,"validity":49}
 original_predictions=[json.loads(x) for x in z.read(
  "P09_AVALIACAO/predictions_P09_SWWC.jsonl").decode("utf8").splitlines() if x.strip()]
 assert len(original_predictions)==168
 inner_bytes=z.read("P09_MODELO/XS_BNF_P09_SWWC.zip")
 with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
  assert inner.testzip() is None,"ZIP do adaptador P09 corrompido"
  adapter_member="XS_BNF_P09_SWWC/adapter_final/adapter_model.safetensors"
  assert digest(inner.read(adapter_member))==EXPECTED_ADAPTER_SHA,"Adaptador P09 incorreto"
  for name in inner.namelist():
   prefix="XS_BNF_P09_SWWC/adapter_final/"
   if not name.startswith(prefix) or name.endswith("/"):continue
   dest=(ADAPTER / name[len(prefix):]).resolve()
   assert dest.is_relative_to(ADAPTER.resolve()),"Entrada ZIP insegura"
   dest.parent.mkdir(parents=True,exist_ok=True)
   with inner.open(name) as fi,open(dest,"wb") as fo:shutil.copyfileobj(fi,fo)
 del inner_bytes
if not ORIGINAL.exists() or filehash(ORIGINAL)!=source_sha:shutil.copy2(source,ORIGINAL)
assert filehash(ORIGINAL)==source_sha
log("AUDITORIA DE DADOS OK: 1000 palavras / 2000 instrucoes treino;"
    " 100 palavras / 200 instrucoes validacao; 168 previsoes historicas preservadas.")
log("ADAPTADOR P09 SHA:",EXPECTED_ADAPTER_SHA)

SYSTEM=("Analyze Chinese word morphology using the SWWC-BNF expressions and "
        "operator labels specified in the task. Follow exactly the requested output "
        "format; do not explain your answer.")
signature=digest(json.dumps({
 "base":BASE,"corpus_sha":EXPECTED_SOURCE_SHA,"adapter_sha":EXPECTED_ADAPTER_SHA,
 "validation_sha":EXPECTED_VAL_SHA,"conditions":CONDITIONS,
 "max_new_tokens":MAX_NEW_TOKENS,"seed":SEED,"version":"P09_validation_4cond_v1"
},sort_keys=True).encode())
config={
 "signature":signature,"model_base":BASE,"domain":"SWWC","experiment":"P09",
 "source_package_sha256":source_sha,
 "source_package_original_sha256":EXPECTED_SOURCE_SHA,"adapter_sha256":EXPECTED_ADAPTER_SHA,
 "training_instructions_sha256":EXPECTED_TRAIN_SHA,
 "validation_instructions_sha256":EXPECTED_VAL_SHA,
 "conditions":list(CONDITIONS),"n_validation_examples":len(validation),
 "n_expected_predictions":len(validation)*len(CONDITIONS),
 "model_original_weights_included":False,
 "decode_strategy":"greedy","temperature":0,"do_sample":False,
 "max_new_tokens":MAX_NEW_TOKENS,"seed":SEED,"system_prompt":SYSTEM,
 "evaluation_status":"EXPLORATORIO_NAO_T1_T5",
 "notes":"Mesmo conjunto de 200 instrucoes de validacao do treinamento P09. "
         "Os 42 itens anteriores, com gabaritos DRAFT, permanecem preservados dentro do ZIP fonte. "
         "Negativos da validade sinteticos, nao arbitrados pelo professor.",
 "remote_dataset":REMOTE_HANDLE,
}
write_json(OUT/"config.json",config)
(OUT/"LEIA_PRIMEIRO.md").write_text(
 "# P09 SWWC-BNF — pacote comparativo\n"
 "800 inferencias: 200 instrucoes de validacao x quatro condicoes.\n"
 "Nao ha nenhum treinamento adicional.\n"
 "Inclui o pacote P09_SWWC_AUDITORIA_COMPLETA.zip, intacto, com "
 "1000 palavras / 2000 instrucoes de treino e 100 palavras / 200 instrucoes de validacao, "
 "adaptador e a avaliacao preliminar anterior de 42 itens x 4 condicoes.\n"
 "Esta rodada usa os 200 itens de validacao do proprio treino, nao os testes T1–T5.\n"
 "XGrammar restringe o formato, sem garantir correção linguistica.\n"
 "A avaliacao oficial depende da versao final dos gabaritos do professor.\n"
 "Os pesos completos da Llama original nao sao distribuidos, so o adaptador QLoRA.\n",
 encoding="utf8")

# Inferir aridade de operadores dos proprios golds; sem inventar regras.
RX=re.compile(r"([A-Za-z][A-Za-z0-9-]*[/‡])<")
AR=defaultdict(set)
for row in train_gold+val_gold:
 expr=row["expr"]
 for match in RX.finditer(expr):
  depth=0;n=1;i=match.end()
  while i<len(expr):
   ch=expr[i]
   if ch=="<":depth+=1
   elif ch==">":
    if depth==0:break
    depth-=1
   elif ch=="," and depth==0:n+=1
   i+=1
  assert i<len(expr),"Expressao gold nao balanceada: "+expr
  AR[match.group(1)].add(n)
assert AR and "VO/" in AR and "MH/" in AR
FW={i:chr(i-0xFEE0) for i in range(0xFF01,0xFF5F)}
FW[0x3000]=" "
def normalize(text):
 text=unicodedata.normalize("NFC",str(text)).translate(FW)
 return re.sub(r"\s+","",text).replace("(","<").replace(")",">")
HAN=r"[\u3400-\u9fff\U00020000-\U0002a6df\u2e80-\u2eff\uf900-\ufaff]"
HAN_FULL=re.compile(HAN+r"{1,8}\Z")
def parse_tree(expr):
 expr=normalize(expr)
 def node(i):
  m=RX.match(expr,i)
  if m:
   op=m.group(1);i=m.end();kids=[]
   while True:
    kid,i=node(i);kids.append(kid)
    if i>=len(expr):raise ValueError("Incompleto")
    if expr[i]==">":i+=1;break
    if expr[i]!=",":raise ValueError("Separador invalido")
    i+=1
   if len(kids) not in AR.get(op,set()):raise ValueError("Aridade nao catalogada")
   return (op,kids),i
  j=i
  while j<len(expr) and expr[j] not in ",<>":j+=1
  leaf=expr[i:j]
  if not (HAN_FULL.fullmatch(leaf) or re.fullmatch("[A-Za-z]{2}",leaf)):
   raise ValueError("Folha invalida: "+leaf)
  return leaf,j
 tree,pos=node(0)
 if pos!=len(expr) or isinstance(tree,str):raise ValueError("Raiz invalida")
 return tree

# Validar todos os gabaritos ANTES de alocar GPU.
for row in validation:
 task=row["task"];gold=row["response"]
 if task=="parse":
  lhs,expr=gold.split("=",1)
  assert lhs.strip()==row["item"] and HAN_FULL.fullmatch(lhs.strip())
  parse_tree(expr)
 elif task=="decode":
  assert HAN_FULL.fullmatch(gold)
 elif task=="validity":
  label,corr=[q.strip() for q in gold.split(";",1)]
  assert label in ("VALID","INVALID")
  if corr!="-":parse_tree(corr)
 else:raise RuntimeError("Tarefa desconhecida: "+str(task))
log("200 GABARITOS VERIFICADOS antes da GPU. Operadores/aridades:",dict(AR))


# Pacote remoto de checkpoints pequeno. Nenhum adaptador grande e enviado a cada checkpoint.
import kagglehub
CASES=[(i,c) for c in CONDITIONS for i in range(len(validation))]
KEYS=set(CASES)
def validated_rows(rs):
 out={}
 for row in rs:
  assert row.get("signature")==signature,"Checkpoint de outro experimento"
  key=(int(row["index"]),row["condition"])
  assert key in KEYS and key not in out,"Indice invalido ou duplicado"
  out[key]=row
 return out
remote=[]
try:
 directory=Path(kagglehub.dataset_download(REMOTE_HANDLE))
 m=directory/"checkpoint_manifest.json"
 p=directory/"predictions.jsonl"
 if m.exists():
  data=json.loads(m.read_text(encoding="utf8"))
  assert data["signature"]==signature,"Dataset remoto contem outro experimento"
  assert p.exists() and filehash(p)==data["sha256"]
  remote=load_jsonl(p)
  assert len(remote)==data["count"]
  log("Retomando",len(remote),"respostas do Kaggle privado")
 elif p.exists():
  raise RuntimeError("Dataset remoto tem respostas sem manifesto. Nao sobrescrever.")
except Exception as exc:
 msg=str(exc).lower()
 if any(v in msg for v in ("not found","404","does not exist","not exist")):
  log("Dataset de backup ainda nao existe; sera criado.")
 else:
  raise RuntimeError("Falha ao consultar dataset remoto: "+str(exc)) from exc
local=load_jsonl(PRED)
merged={}
for origin in (remote,local):
 for key,value in validated_rows(origin).items():
  if key in merged:assert merged[key]==value,"Conflito local versus remoto"
  merged[key]=value
with PRED.open("w",encoding="utf8") as f:
 for key in CASES:
  if key in merged:f.write(json.dumps(merged[key],ensure_ascii=False)+"\n")
DONE=set(merged)
log("RESPOSTAS RECUPERADAS:",len(DONE),"/",len(CASES))

def persist(stage):
 rs=load_jsonl(PRED)
 keys=validated_rows(rs)
 assert len(rs)==len(keys)
 for entry in UP.iterdir():
  if entry.is_file() and entry.name.startswith("commit_"):entry.unlink()
 shutil.copy2(PRED,UP/"predictions.jsonl")
 shutil.copy2(OUT/"config.json",UP/"config.json")
 marker_name="commit_"+uuid.uuid4().hex+".json"
 marker={"signature":signature,"count":len(rs),"sha256":filehash(PRED),
         "stage":stage,"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())}
 write_json(UP/"checkpoint_manifest.json",marker)
 write_json(UP/marker_name,marker)
 with zipfile.ZipFile(UP/"checkpoint_recuperacao.zip","w",zipfile.ZIP_DEFLATED) as z:
  for name in ("predictions.jsonl","config.json","checkpoint_manifest.json"):
   z.write(UP/name,name)
 log("Subindo backup remoto",stage,len(rs),"/",len(CASES))
 kagglehub.dataset_upload(REMOTE_HANDLE,str(UP),
                          version_notes="P09 SWWC quatro condicoes "+stage+" "+str(len(rs)))
 verified=False
 for attempt in range(15):
  try:
   p=Path(kagglehub.dataset_download(REMOTE_HANDLE,path=marker_name,force_download=True))
   if p.is_dir():p=p/marker_name
   m=json.loads(p.read_text(encoding="utf8"))
   remote_pred=Path(kagglehub.dataset_download(REMOTE_HANDLE,path="predictions.jsonl",
                                               force_download=True))
   if remote_pred.is_dir():remote_pred=remote_pred/"predictions.jsonl"
   if m==marker and remote_pred.exists() and filehash(remote_pred)==marker["sha256"]:
    verified=True;break
  except Exception:pass
  time.sleep(5)
 if not verified:raise RuntimeError("Backup REMOTO nao verificado; execucao interrompida")
 log("BACKUP CONFIRMADO:",len(rs),"/",len(CASES))
persist("preflight")

# Dependencias e carregamento em quatro bits (sem treinar).
for mod,pkg in (("bitsandbytes","bitsandbytes"),("peft","peft"),
                ("accelerate","accelerate"),("xgrammar","xgrammar==0.2.9")):
 if importlib.util.find_spec(mod) is None:
  log("Instalando",pkg)
  subprocess.check_call([sys.executable,"-m","pip","install","-q",pkg])
import torch,transformers,xgrammar as xgr
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
from peft import PeftModel
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
assert torch.cuda.is_available(),"Ative GPU Tesla T4 no Kaggle"
set_seed(SEED)
TOKEN=os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if not TOKEN:
 try:
  from kaggle_secrets import UserSecretsClient
  TOKEN=UserSecretsClient().get_secret("HF_TOKEN")
 except Exception:pass
assert TOKEN,"Habilite o secret HF_TOKEN no Kaggle"
log("GPU:",torch.cuda.get_device_name(0))
tok=AutoTokenizer.from_pretrained(BASE,token=TOKEN,use_fast=True)
tok.pad_token=tok.pad_token or tok.eos_token
EOS=[tok.eos_token_id]
eot=tok.convert_tokens_to_ids("<|eot_id|>")
if isinstance(eot,int) and eot>=0 and eot not in EOS:EOS.append(eot)
model_kw={
 "token":TOKEN,"device_map":{"":0},"low_cpu_mem_usage":True,
 "attn_implementation":"eager",
 "quantization_config":BitsAndBytesConfig(
  load_in_4bit=True,bnb_4bit_quant_type="nf4",
  bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
}
model_kw["dtype" if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else "torch_dtype"]=torch.float16
gc.collect()
torch.cuda.empty_cache()
log("Carregando Llama 3 8B em 4 bits; nenhum treinamento sera feito")
model=AutoModelForCausalLM.from_pretrained(BASE,**model_kw)
model=PeftModel.from_pretrained(model,str(ADAPTER),adapter_name="P09",is_trainable=False)
model.eval()
VOCAB=model.get_output_embeddings().weight.shape[0]
assert VOCAB>=len(tok)
compiler=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(
 tok,vocab_size=VOCAB,stop_token_ids=EOS))
GRAMS={};COMPILED={}

def make_grammar(task,target=""):
 # Gramaticas com os operadores e aridades observados no gold SWWC (nao forcam a formula correta).
 lines=[
  r"han ::= [\u3400-\u9fff\U00020000-\U0002a6df\u2e80-\u2eff\uf900-\ufaff]",
  r"leaf ::= han{1,8} | [A-Za-z] [A-Za-z]"
 ]
 arities=sorted({num for nums in AR.values() for num in nums})
 for n in arities:
  ops=sorted(op for op,nums in AR.items() if n in nums)
  lines.append("op"+str(n)+" ::= "+" | ".join(json.dumps(op,ensure_ascii=False) for op in ops))
 for depth in range(7):
  child="leaf" if depth==0 else "expr"+str(depth-1)
  alts=["leaf"]
  roots=[]
  for n in arities:
   form="op"+str(n)+' "<" '+(' "," '.join([child]*n))+' ">"'
   alts.append(form);roots.append(form)
  lines.append("expr"+str(depth)+" ::= "+" | ".join(alts))
  lines.append("tree"+str(depth)+" ::= "+" | ".join(roots))
 if task=="parse":
  root=json.dumps(target+" = ",ensure_ascii=False)+" tree6"
 elif task=="decode":
  root="han{1,8}"
 elif task=="validity":
  root='"VALID; -" | "INVALID; " tree6'
 else:raise ValueError(task)
 return "root ::= "+root+"\n"+"\n".join(lines)+"\n"

# Precompilar todas as gramaticas necessarias (pode demorar; evita oscilacao durante a avaliacao).
for task in ("parse","decode","validity"):
 targets=sorted({r["item"] for r in validation if r["task"]=="parse"}) if task=="parse" else [""]
 for target in targets:
  key=(task,target); grammar=make_grammar(*key)
  COMPILED[key]=compiler.compile_grammar(grammar)
  GRAMS[key]=grammar
for row in validation:
 key=(row["task"],row["item"] if row["task"]=="parse" else "")
 matcher=xgr.GrammarMatcher(COMPILED[key])
 if not (matcher.accept_string(row["response"]) and matcher.is_completed()):
  raise RuntimeError("XGrammar rejeitou o gabarito do item "+row["item"]+
                     " tarefa "+row["task"]+": "+row["response"])
(OUT/"gramaticas.ebnf.txt").write_text(
 "\n".join("### "+str(key)+"\n"+g for key,g in GRAMS.items()),
 encoding="utf8")
log("GABARITOS ACEITOS por XGrammar:",len(validation),"/",len(validation))

def extract_score(raw,row,hit_limit):
 task=row["task"];target=row["item"];gold=row["response"]
 lines=[x.strip() for x in raw.split("</think>")[-1].splitlines() if x.strip()]
 result={"extracted":"","S":None,"C":None,"J":None,"F":0,"exact":0,
         "D":int(hit_limit),"error_type":"unparsed"}
 if task=="parse":
  candidate=next((x for x in lines if re.match(r"^\S+\s*=\s*\S+",x)),None)
  if not candidate:return result
  lhs,expr=[x.strip() for x in candidate.split("=",1)]
  result["extracted"]=candidate
  try:parse_tree(expr)
  except ValueError:
   result["error_type"]="bad_structure";return result
  result["F"]=int(HAN_FULL.fullmatch(lhs) is not None)
  result["C"]=int(lhs==target)
  result["S"]=int(normalize(expr)==normalize(gold.split("=",1)[1]))
  result["exact"]=int(bool(result["S"] and result["C"]))
  result["error_type"]="" if result["exact"] else "different_expression_or_word"
 elif task=="decode":
  candidate=next((x for x in lines if HAN_FULL.fullmatch(x)),None)
  if not candidate:return result
  result["extracted"]=candidate
  result["F"]=1;result["C"]=int(candidate==gold)
  result["exact"]=result["C"]
  result["error_type"]="" if result["exact"] else "different_word"
 elif task=="validity":
  candidate=next((x for x in lines if re.fullmatch(r"(VALID|INVALID)\s*;\s*(.+)",x,re.I)),None)
  if not candidate:return result
  label,corr=[x.strip() for x in candidate.split(";",1)]
  correct_label,correct_corr=[x.strip() for x in gold.split(";",1)]
  if corr!="-":
   try:parse_tree(corr)
   except ValueError:
    result["error_type"]="bad_correction";return result
  result["extracted"]=candidate;result["F"]=1
  result["J"]=int(label.upper()==correct_label)
  result["S"]=int(normalize(corr)==normalize(correct_corr))
  result["exact"]=int(bool(result["J"] and result["S"]))
  result["error_type"]="" if result["exact"] else "wrong_judgment_or_correction"
 result["D"]=int(bool(hit_limit) or
                (len(raw)>80 and any(raw.count(p)>=3 for p in (raw[:20],raw[10:30]))) or
                (len(raw)>90 and row["prompt"] in raw))
 return result

def infer(index,condition):
 row=validation[index];trained=condition.startswith("qlora")
 key=(row["task"],row["item"] if row["task"]=="parse" else "")
 chat=tok.apply_chat_template(
  [{"role":"system","content":SYSTEM},{"role":"user","content":row["prompt"]}],
  tokenize=False,add_generation_prompt=True)
 inputs=tok(chat,return_tensors="pt",add_special_tokens=False).to("cuda:0")
 opts={"do_sample":False,"num_beams":1,"max_new_tokens":MAX_NEW_TOKENS,
       "pad_token_id":tok.eos_token_id,"eos_token_id":EOS,"use_cache":True}
 if condition.endswith("xgrammar"):
  opts["logits_processor"]=[XGrammarProcessor(COMPILED[key])]
 began=time.time()
 with torch.inference_mode():
  if trained:generated=model.generate(**inputs,**opts)
  else:
   with model.disable_adapter():generated=model.generate(**inputs,**opts)
 new=generated[0,inputs["input_ids"].shape[1]:]
 raw=tok.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)
 hit_limit=bool(new.numel()>=MAX_NEW_TOKENS and int(new[-1]) not in EOS)
 record={"signature":signature,"index":index,"condition":condition,
         "task":row["task"],"item":row["item"],"prompt":row["prompt"],
         "gold":row["response"],"raw_output":raw,"n_tokens":int(new.numel()),
         "hit_limit":hit_limit,"time_s":round(time.time()-began,2)}
 record.update(extract_score(raw,row,hit_limit))
 del generated,new,inputs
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
 summary={"run":"P09_SWWC_06122026_AVALIACAO_4",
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
  z.write(ORIGINAL,"P09_FONTE_ORIGINAL/P09_SWWC_AUDITORIA_COMPLETA.zip",
          compress_type=zipfile.ZIP_STORED)
  for name in ("predictions.jsonl","scores.json","comparacao_por_item.csv",
               "config.json","LEIA_PRIMEIRO.md","gramaticas.ebnf.txt"):
   p=OUT/name
   if p.exists():z.write(p,"P09_COMPARATIVO/"+name,compress_type=zipfile.ZIP_DEFLATED)
 with zipfile.ZipFile(tmp) as z:
  if z.testzip() is not None:raise RuntimeError("ZIP comparativo corrompido")
  assert "P09_COMPARATIVO/scores.json" in z.namelist()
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
log("CONCLUIDO: P09 comparativo 800/800")
for cond,v in summary["by_condition"].items():
 log(cond,":",v["correct"],"/",v["n"],"| validade sintatica",v["F_n"],"/",v["n"])
log("PACOTE FINAL:",FINAL)
log("SHA256:",filehash(FINAL))
log("BACKUP REMOTO DAS RESPOSTAS:", "https://www.kaggle.com/datasets/"+REMOTE_HANDLE)
log("BAIXE O PACOTE COMPLETO APOS CONCLUIDO.")
