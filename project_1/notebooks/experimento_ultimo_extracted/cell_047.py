# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 47

# XS-BNF T3 V3 - UMA CELULA KAGGLE - checkpoint remoto verificado
# Entrada: P09 e P10 no Kaggle Add Input; 2 corpora ZIP auditados e draft.
# Saida REMOTA: https://www.kaggle.com/datasets/gabrielgasg/xs-bnf-t3-checkpoints
# NAO TREINA. Usa novamente os mesmos adaptadores, em 480 geracoes.

import os, re, sys, json, gc, time, math, csv, shutil, zipfile, hashlib, uuid
import subprocess, importlib.util, inspect, unicodedata
from pathlib import Path
from collections import Counter, defaultdict

HANDLE='gabrielgasg/xs-bnf-t3-checkpoints'
BASE='meta-llama/Meta-Llama-3-8B-Instruct'
ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working/XS_BNF_T3_V3')
UPLOAD=Path('/kaggle/working/XS_BNF_T3_UPLOAD')
ZIP=Path('/kaggle/working/XS_BNF_DIAGNOSTICO_T3_V3.zip')
PRED=OUT/'predictions.jsonl'
OUT.mkdir(parents=True,exist_ok=True)
UPLOAD.mkdir(parents=True,exist_ok=True)
SAVE_EVERY=12
MAX_NEW_TOKENS=192  # limite identico para todas as 4 condicoes
SEED=20261205
CONDITIONS=('base_free','qlora_free','base_xgrammar','qlora_xgrammar')
AH={'P09':'03b8c1f66bf197b839152463228ff9f4a00d5b58ec8b9d4aaa40507508b793ce',
    'P10':'10fbec7ea8b776b31eea53c06d7ea1ea94bfafe775d6de6e6ff93fc3dd625f58'}
PH='2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641'
GH='a2134b1408c1d45242cee3e41e7b0c013d3b3e64ff0500dbb162b6430bec31f3'


def log(*args): print('[T3 REMOTO]',*args,flush=True)
def sha(b): return hashlib.sha256(b).hexdigest()
def hashfile(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(2**20),b''): h.update(c)
 return h.hexdigest()
def jl(b):
 return [json.loads(s) for s in b.decode('utf-8').splitlines() if s.strip()]
def readjl(p): return jl(p.read_bytes()) if p.exists() else []
def writejson(p,obj):
 p.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')

def find_blob(filename,expected):
 for f in ROOT.rglob(filename):
  if f.is_file():
   b=f.read_bytes()
   if sha(b)==expected: return b
 for z in ROOT.rglob('*.zip'):
  try:
   with zipfile.ZipFile(z) as f:
    for n in f.namelist():
     if n==filename or n.endswith('/'+filename):
      b=f.read(n)
      if sha(b)==expected: return b
  except (zipfile.BadZipFile,OSError): pass
 raise FileNotFoundError('Arquivo auditado ausente de Add Input: '+filename)

def find_jsonl(domain,kind):
 filename=domain+'/'+kind+'_gold.jsonl'
 for p in ROOT.rglob(kind+'_gold.jsonl'):
  if domain in p.parts: return jl(p.read_bytes())
 for z in ROOT.rglob('*.zip'):
  try:
   with zipfile.ZipFile(z) as f:
    if filename in f.namelist(): return jl(f.read(filename))
  except (zipfile.BadZipFile,OSError): pass
 raise FileNotFoundError(filename)

def adapter_path(key):
 for p in ROOT.rglob('adapter_model.safetensors'):
  if p.stat().st_size==167832240 and hashfile(p)==AH[key] and (p.parent/'adapter_config.json').exists():
   log('Adaptador',key,'validado:',p)
   return p.parent
 for p in ROOT.rglob('*.zip'):
  if key.lower() not in str(p).lower(): continue
  try:
   with zipfile.ZipFile(p) as z:
    for fn in z.namelist():
     if not fn.endswith('/adapter_model.safetensors') or z.getinfo(fn).file_size!=167832240: continue
     dest=OUT/'_adapters'/key
     dest.mkdir(parents=True,exist_ok=True)
     with z.open(fn) as src,(dest/'adapter_model.safetensors').open('wb') as dst:
      shutil.copyfileobj(src,dst)
     if hashfile(dest/'adapter_model.safetensors')!=AH[key]: continue
     (dest/'adapter_config.json').write_bytes(z.read(fn.rsplit('/',1)[0]+'/adapter_config.json'))
     return dest
  except (zipfile.BadZipFile,OSError,KeyError): pass
 raise FileNotFoundError('Adaptador '+key+' indisponivel no Kaggle Add Input')

# =====================================================
# 1. TESTES, GABARITOS E IDENTIDADE DO EXPERIMENTO
# =====================================================
log('Verificando as fontes antes de usar GPU...')
P=[x for x in jl(find_blob('prompts_sem_gabarito.jsonl',PH))
   if x['tarefa']=='Parse' and x['phrasing'] in ('EN-B','ZH','PT')
   and (re.fullmatch(r'A(?:0[1-9]|1[0-9]|2[0-2])',x['source_id'])
        or re.fullmatch(r'B(?:0[1-9]|1[0-8])',x['source_id']))]
G={x['id']:x for x in jl(find_blob('itens_76_gold_DRAFT.jsonl',GH))}
assert len(P)==120 and len({p['source_id'] for p in P})==40
A={d:{k:find_jsonl(d,k) for k in ('train','val')} for d in ('SWPC','SWWC')}
assert all(len(A[d]['train'])==1000 and len(A[d]['val'])==100 for d in A)
assert all(not({p['item'] for p in P if p['tipo']==d} &
                {r['target'] for a in A[d].values() for r in a}) for d in A),'Vazamento lexical exato'

CONFIG={'protocol':'XS-BNF-v0.1-DRAFT','round':'T3-V3','model':BASE,
        'prompt_sha256':PH,'gold_sha256':GH,'adapter_sha256':AH,
        'conditions':CONDITIONS,'max_new_tokens':MAX_NEW_TOKENS,
        'seed':SEED,'n_expected':480,'scoring':'stricto-literal-syntax-v3',
        'rephrasing':['EN-B','ZH','PT'],'items':'A01-A22_B01-B18'}
SIGNATURE=sha(json.dumps(CONFIG,ensure_ascii=False,sort_keys=True).encode())
CONFIG['signature']=SIGNATURE
cfg=OUT/'config.json'
if cfg.exists():
 assert json.loads(cfg.read_text())['signature']==SIGNATURE,'Config antiga diferente'
writejson(cfg,CONFIG)

# =====================================================
# 2. CARREGAR PROGRESSO REMOTO E PROTEGER VERSOES
# =====================================================
import kagglehub

log('Lendo checkpoint de',HANDLE)
remotedir=Path(kagglehub.dataset_download(HANDLE))
remote_pred=remotedir/'predictions.jsonl'
remote_manifest=remotedir/'checkpoint_manifest.json'
remote_config=remotedir/'config.json'
remote_rows=[]
if remote_pred.exists() or remote_manifest.exists():
 assert all(p.exists() for p in (remote_pred,remote_manifest,remote_config)),('Checkpoint remoto incompleto; nao sobrescrever',remotedir)
 rc=json.loads(remote_config.read_text(encoding='utf8'))
 assert rc['signature']==SIGNATURE,'Dataset remoto pertence a outra configuracao; PARANDO'
 rm=json.loads(remote_manifest.read_text(encoding='utf8'))
 remote_rows=readjl(remote_pred)
 assert rm['count']==len(remote_rows)
 assert rm['sha256']==hashfile(remote_pred)
 assert rm['signature']==SIGNATURE
 log('RESGATADAS DO DATASET:',len(remote_rows),'respostas')
else:
 log('Dataset contem somente arquivo de teste. Nova avaliacao iniciada.')

local_rows=readjl(PRED)
for rows in (remote_rows,local_rows):
 assert all(r.get('signature')==SIGNATURE for r in rows)
 assert len({(r['item_id'],r['condition']) for r in rows})==len(rows),'Duplicatas de respostas'
merged={(r['item_id'],r['condition']):r for r in remote_rows}
for r in local_rows:
 k=(r['item_id'],r['condition'])
 if k in merged: assert merged[k]==r,'Conflito entre resposta local/remota'
 merged[k]=r
CASES=[(p,c) for p in P for c in CONDITIONS]
ALL_KEYS={(p['item_id'],c) for p,c in CASES}
assert set(merged).issubset(ALL_KEYS),'Checkpoint de outro conjunto de perguntas'
with PRED.open('w',encoding='utf8') as f:
 for p,c in CASES:
  if (p['item_id'],c) in merged:
   f.write(json.dumps(merged[(p['item_id'],c)],ensure_ascii=False)+'\n')
DONE=set(merged)
log('TOTAL RECUPERADO:',len(DONE),'/ 480; pendentes:',480-len(DONE))

# Cada envio inclui marcador com nome unico. O codigo so prossegue
# apos ENVIAR e LER DE VOLTA o mesmo marcador e predictions.jsonl.
# Se o Kaggle atrasar no processamento ou falhar, PARAMOS.

def remote_save(stage):
 rows=readjl(PRED)
 keys={(r['item_id'],r['condition']) for r in rows}
 assert len(rows)==len(keys) and len(rows)<=480
 assert all(r['signature']==SIGNATURE for r in rows)
 marker_name='commit_'+uuid.uuid4().hex+'.json'
 marker={'signature':SIGNATURE,'count':len(rows),'sha256':hashfile(PRED),
         'checkpoint_stage':stage,'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
 shutil.copy2(PRED,UPLOAD/'predictions.jsonl')
 shutil.copy2(cfg,UPLOAD/'config.json')
 writejson(UPLOAD/'checkpoint_manifest.json',marker)
 writejson(UPLOAD/marker_name,marker)
 # Inclui ZIP de recuperacao; nao contem adaptadores nem outros pesos.
 localzip=OUT/'XS_BNF_T3_checkpoint.zip'
 with zipfile.ZipFile(localzip,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as zz:
  for src in (PRED,cfg,UPLOAD/'checkpoint_manifest.json'):
   zz.write(src,src.name)
 shutil.copy2(localzip,UPLOAD/'XS_BNF_T3_checkpoint.zip')
 for name in ('scores.json','comparacao.csv','LIMITACOES.md'):
  src=OUT/name
  if src.exists(): shutil.copy2(src,UPLOAD/name)

 log('ENVIANDO BACKUP REMOTO:',len(rows),'/480 -',stage)
 # Se o upload falhar, proibe continuar a gerar sem backup.
 kagglehub.dataset_upload(HANDLE,str(UPLOAD),version_notes=f'T3 V3 {stage}: {len(rows)}/480')

 # Verifica gravacao em um arquivo NOVO, impossivel de vir de versao antiga.
 # Nao confundir sucesso do comando com gravacao ja disponivel.
 ok=False
 for tries in range(24):
  try:
   rp=Path(kagglehub.dataset_download(HANDLE,path=marker_name))
   if rp.is_dir(): rp=rp/marker_name
   data=json.loads(rp.read_text(encoding='utf8'))
   pred_remote=rp.parent/'predictions.jsonl'
   if (data==marker and pred_remote.exists()
       and hashfile(pred_remote)==marker['sha256']):
    ok=True
    break
  except (OSError,ValueError,RuntimeError,KeyError,json.JSONDecodeError):
   pass
  time.sleep(5)
 if not ok:
  raise RuntimeError('UPLOAD FEITO, MAS LEITURA REMOTA NAO CONFIRMADA. PARADO PARA PROTEGER GPU.')
 log('BACKUP REMOTO CONFERIDO:',len(rows),'/480; dataset:',HANDLE)
 return len(rows)

# Preflight 0 ou checkpoint de retomada antes de carregar o Llama.
# Se Kaggle nao aceitar uma nova versao, nem iniciamos a inferencia.
remote_save('preflight')

# =====================================================
# 3. OPERADORES, ARIDADE E CORRECAO DO AVALIADOR
# =====================================================
RX=re.compile(r'([A-Za-z][A-Za-z0-9-]*[/‡]?)<')
AR={d:defaultdict(set) for d in A}
for d in A:
 for part in A[d].values():
  for rec in part:
   f=rec['expr']
   for m in RX.finditer(f):
    depth=0; commas=0; i=m.end()
    while i<len(f):
     c=f[i]
     if c=='<': depth+=1
     elif c=='>':
      if depth==0: break
      depth-=1
     elif c==',' and depth==0: commas+=1
     i+=1
    assert i<len(f),(d,f)
    AR[d][m.group(1)].add(commas+1)
for op,n in {'RED2/':2,'TRY/':2,'REP/':2,'PRA/':1,'CO/':2,'MH/':2}.items():
 AR['SWWC'][op].add(n)

HAN_RE=re.compile(r'[\u3400-\u9fff\U00020000-\U0002a6df]+\Z')
FW={ord(chr(k)):chr(k-0xFEE0) for k in range(0xFF01,0x5F)}
FW[0x3000]=' '
def norm(s):
 s=unicodedata.normalize('NFC',str(s)).translate(FW)
 return re.sub(r'\s+','',s).replace('(','<').replace(')','>')
def tree_parse(expr,d):
 s=norm(expr)
 if d=='SWWC' and s=='LEX': return ('LEX',[])
 def parse(i):
  m=RX.match(s,i)
  if m:
   op=m.group(1); i=m.end(); kids=[]
   while True:
    k,i=parse(i); kids.append(k)
    if i>=len(s): raise ValueError('truncated')
    if s[i]=='>': i+=1; break
    if s[i]!=',': raise ValueError('comma')
    i+=1
   if len(kids) not in AR[d].get(op,set()): raise ValueError('arity_or_operator')
   return (op,kids),i
  j=i
  while j<len(s) and s[j] not in ',<>': j+=1
  leaf=s[i:j]
  if not HAN_RE.fullmatch(leaf): raise ValueError('leaf')
  return leaf,j
 t,end=parse(0)
 if end!=len(s) or isinstance(t,str): raise ValueError('root_or_trailing')
 return t
def leaves(t):
 if isinstance(t,str): return [] if t=='LEX' else [t]
 return sum([leaves(child) for child in t[1]],[])
def rootop(t): return t[0] if isinstance(t,tuple) else t
def extract(raw):
 for line in raw.split('</think>')[-1].splitlines():
  line=line.strip().strip('`')
  if re.match(r'^\S+\s*=\s*\S+',line): return line
 return ''
def score(raw,expected,target,domain):
 res={'extracted':extract(raw),'exact':0,'S':0,'F':0,
      'root_operator_correct':0,'leaf_multiset_correct':0,
      'leaf_sequence_correct':0,'target_copy':0,'error_type':'no_formatted_answer'}
 if not res['extracted']: return res
 name,sep,expr=norm(res['extracted']).partition('=')
 res['target_copy']=int(bool(sep) and name==norm(target))
 if not sep: return res
 try: p_tree=tree_parse(expr,domain)
 except ValueError:
  res['error_type']='invalid_expression';return res
 g_tree=tree_parse(expected,domain)
 res['F']=int(res['target_copy']) # formato completo exige o alvo correto
 res['S']=int(norm(expr)==norm(expected))
 res['exact']=int(bool(res['S'] and res['target_copy']))
 res['root_operator_correct']=int(rootop(p_tree)==rootop(g_tree))
 res['leaf_multiset_correct']=int(Counter(leaves(p_tree))==Counter(leaves(g_tree)))
 res['leaf_sequence_correct']=int(leaves(p_tree)==leaves(g_tree))
 if res['exact']: res['error_type']='correct'
 elif not res['target_copy']: res['error_type']='wrong_target'
 elif not res['root_operator_correct']: res['error_type']='wrong_root_operator'
 elif not res['leaf_multiset_correct']: res['error_type']='wrong_components'
 elif not res['leaf_sequence_correct']: res['error_type']='wrong_order'
 else: res['error_type']='wrong_subtree'
 return res

for p in P: tree_parse(G[p['source_id']]['gold_rascunho'],p['tipo'])
log('40 gabaritos DRAFT aceitos no parser independente.')

# =====================================================
# 4. MODELO / XGRAMMAR - SOMENTE INFERENCIA
# =====================================================
for mod,pkg in [('bitsandbytes','bitsandbytes'),('peft','peft'),
                ('accelerate','accelerate'),('xgrammar','xgrammar==0.2.9')]:
 if importlib.util.find_spec(mod) is None:
  subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
import torch, transformers, xgrammar as xgr
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
from peft import PeftModel
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
assert torch.cuda.is_available(),'Ative Tesla T4 no Kaggle'
free,total=torch.cuda.mem_get_info(0)
log('GPU',torch.cuda.get_device_name(0),'livre',round(free/2**30,2),'GiB')
assert free>8*2**30,'GPU ainda ocupada; reinicie a sessao (backup remoto esta salvo).'
TOKEN=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
if not TOKEN:
 try:
  from kaggle_secrets import UserSecretsClient
  TOKEN=UserSecretsClient().get_secret('HF_TOKEN')
 except Exception: pass
assert TOKEN,'Adicione HF_TOKEN nos Kaggle Secrets'
set_seed(SEED)
tok=AutoTokenizer.from_pretrained(BASE,token=TOKEN,use_fast=True)
tok.pad_token=tok.pad_token or tok.eos_token
EOS=[tok.eos_token_id]
eot=tok.convert_tokens_to_ids('<|eot_id|>')
if isinstance(eot,int) and eot>=0 and eot not in EOS: EOS.append(eot)
kwargs={'token':TOKEN,'device_map':{'':0},'low_cpu_mem_usage':True,
        'quantization_config':BitsAndBytesConfig(load_in_4bit=True,
           bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,
           bnb_4bit_use_double_quant=True),'attn_implementation':'eager'}
kwargs['dtype' if 'dtype' in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else 'torch_dtype']=torch.float16
model=AutoModelForCausalLM.from_pretrained(BASE,**kwargs)
model=PeftModel.from_pretrained(model,str(adapter_path('P09')),adapter_name='P09',is_trainable=False)
model.load_adapter(str(adapter_path('P10')),adapter_name='P10',is_trainable=False)
model.eval()
VOCAB=int(model.get_output_embeddings().weight.shape[0])
assert VOCAB>=len(tok)>128001,'XGrammar: tamanho de vocabulario nao corrigido'
compiler=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(
 tok,vocab_size=VOCAB,stop_token_ids=EOS))
COMPILED={}
GRAMMAR={}
HANCLASS='[\u3400-\u9fff\U00020000-\U0002a6df]+'
def grammar_for(d,target):
 rules=[]; forms=[]
 for n,rule in ((1,'unary'),(2,'binary'),(3,'ternary')):
  ops=sorted(o for o,ar in AR[d].items() if n in ar)
  if not ops: continue
  rules.append(rule+' ::= '+' | '.join(json.dumps(x,ensure_ascii=False) for x in ops))
  forms.append(rule+' "<" '+(' "," '.join(['arg']*n))+' ">"')
 if d=='SWWC': forms.append('"LEX"')
 return '\n'.join([
   'root ::= '+json.dumps(target+' = ',ensure_ascii=False)+' tree',
   'tree ::= '+' | '.join(forms),'arg ::= leaf | tree',
   'leaf ::= '+HANCLASS,*rules])+'\n'
for (d,target) in sorted({(p['tipo'],p['item']) for p in P}):
 txt=grammar_for(d,target)
 cc=compiler.compile_grammar(txt)
 sid=next(p['source_id'] for p in P if p['tipo']==d and p['item']==target)
 gold=target+' = '+G[sid]['gold_rascunho']
 matcher=xgr.GrammarMatcher(cc)
 assert matcher.accept_string(gold) and matcher.is_completed(),('gold not accepted',d,target)
 COMPILED[(d,target)]=cc
 GRAMMAR[(d,target)]=txt
# Controle negativo (SWWC): a expressao incompleta precisa ser rejeitada.
assert not xgr.GrammarMatcher(COMPILED[('SWWC','跳舞')]).accept_string('跳舞 = SUF/<SU>')
(OUT/'gramaticas.ebnf.txt').write_text(
 '\n\n'.join('### '+str(k)+'\n'+v for k,v in GRAMMAR.items()),encoding='utf8')
log('Gramaticas compiladas; 40 gabaritos aceitos; controle negativo rejeitado.')

SYSTEM={
 'SWPC':'Analyze Chinese character composition using SWPC-BNF. Reply only in the exact requested format, no explanation.',
 'SWWC':'Analyze Chinese word morphology using SWWC-BNF. Reply only in the exact requested format, no explanation.'}

def infer(p,cond):
 d=p['tipo'];target=p['item'];trained=cond.startswith('qlora')
 if trained: model.set_adapter('P10' if d=='SWPC' else 'P09')
 chat=tok.apply_chat_template([
  {'role':'system','content':SYSTEM[d]},
  {'role':'user','content':p['prompt']}
 ],tokenize=False,add_generation_prompt=True)
 inp=tok(chat,return_tensors='pt',add_special_tokens=False).to('cuda:0')
 opts={'max_new_tokens':MAX_NEW_TOKENS,'do_sample':False,'num_beams':1,
       'use_cache':True,'pad_token_id':tok.eos_token_id,'eos_token_id':EOS}
 if cond.endswith('xgrammar'):
  opts['logits_processor']=[XGrammarProcessor(COMPILED[(d,target)])]
 start=time.time()
 with torch.inference_mode():
  if trained: ids=model.generate(**inp,**opts)
  else:
   with model.disable_adapter(): ids=model.generate(**inp,**opts)
 tokens=ids[0,inp['input_ids'].shape[1]:]
 raw=tok.decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)
 gold=G[p['source_id']]['gold_rascunho']
 rec={'signature':SIGNATURE,'item_id':p['item_id'],'source_id':p['source_id'],
      'domain':d,'condition':cond,'phrasing':p['phrasing'],
      'set':p['set'],'target':target,'prompt':p['prompt'],
      'gold_DRAFT':target+' = '+gold,
      'root_gold_operator':rootop(tree_parse(gold,d)),
      'raw_output':raw,'n_tokens':int(len(tokens)),
      'hit_limit':bool(len(tokens)>=MAX_NEW_TOKENS and int(tokens[-1]) not in EOS),
      'time_s':round(time.time()-start,2)}
 rec.update(score(raw,gold,target,d))
 return rec

# =====================================================
# 5. GERACOES E BACKUPS PERMANENTES AUTOMATICOS
# =====================================================
new=0
try:
 for p,c in CASES:
  key=(p['item_id'],c)
  if key in DONE: continue
  rec=infer(p,c)
  with PRED.open('a',encoding='utf8') as f:
   f.write(json.dumps(rec,ensure_ascii=False)+'\n')
   f.flush()
   os.fsync(f.fileno())
  DONE.add(key)
  new+=1
  if new%SAVE_EVERY==0:
   remote_save('progresso')
   log('PENDENTES:',480-len(DONE))
except BaseException as exc:
 log('INTERRUPCAO:',type(exc).__name__,str(exc)[:350])
 if new%SAVE_EVERY:
  try: remote_save('interrupcao')
  except Exception as e: log('FALHA NO BACKUP DA INTERRUPCAO:',repr(e))
 raise

# =====================================================
# 6. RESULTADOS FINAIS + ULTIMA VERSAO REMOTA
# =====================================================
R=readjl(PRED)
assert len(R)==480 and len(DONE)==480

def wilson(k,n):
 if not n: return None
 z=1.96;p=k/n;den=1+z*z/n
 center=(p+z*z/(2*n))/den
 mag=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [round(max(0,center-mag),4),round(min(1,center+mag),4)]
def stat(rows):
 out={'n':len(rows),'errors':dict(Counter(r['error_type'] for r in rows))}
 for m in ('exact','S','F','root_operator_correct','leaf_multiset_correct','target_copy'):
  n=len(rows);k=sum(int(r[m]) for r in rows)
  out[m]={'k':k,'n':n,'rate':round(k/n,4) if n else None,'wilson95':wilson(k,n)}
 return out
summary={d:{
 'by_condition':{c:stat([r for r in R if r['domain']==d and r['condition']==c]) for c in CONDITIONS},
 'by_phrasing':{ph:{c:stat([r for r in R if r['domain']==d and r['phrasing']==ph and r['condition']==c]) for c in CONDITIONS}
                for ph in ('EN-B','ZH','PT')},
 'by_operator':{op:{c:stat([r for r in R if r['domain']==d and r['root_gold_operator']==op and r['condition']==c])
                  for c in CONDITIONS} for op in sorted({r['root_gold_operator'] for r in R if r['domain']==d})}}
 for d in ('SWPC','SWWC')}
writejson(OUT/'scores.json',summary)
keys=('item_id','domain','condition','phrasing','target','root_gold_operator','gold_DRAFT','extracted',
      'S','exact','F','root_operator_correct','leaf_multiset_correct','target_copy','error_type','n_tokens','hit_limit','time_s')
with (OUT/'comparacao.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore')
 w.writeheader();w.writerows(R)
(OUT/'LIMITACOES.md').write_text(
 '# XS-BNF T3 V3 — exploratorio, DRAFT\n'
 '- Os 40 alvos lexicais repetem-se em 3 formulacoes; nao sao 120 itens independentes.\n'
 '- QLoRA P09 e P10 sao os mesmos pesos previamente treinados, sem retreinamento.\n'
 '- XGrammar fixa o alvo na saida nas condicoes restritas, nao confundir com predicao independente.\n'
 '- Regras de aridade estimadas dos corpus; PRA e RED2 tem cobertura muito pequena ou ausente.\n'
 '- MH e MH-CLS nao sao tratados como equivalentes.\n'
 '- Limite de geracao: 192 novos tokens, igual nas quatro condicoes.\n'
 '- Gabaritos e protocolo DRAFT pendentes de congelamento pelo professor.\n',encoding='utf8')
with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
 for name in ('config.json','predictions.jsonl','scores.json','comparacao.csv','LIMITACOES.md','gramaticas.ebnf.txt'):
  z.write(OUT/name,name)
shutil.copy2(ZIP,UPLOAD/ZIP.name)
remote_save('FINAL_480')
log('CONCLUIDO: 480/480, COPIA REMOTA CONFERIDA.')
log('ABRA A PAGINA DO DATASET: https://www.kaggle.com/datasets/'+HANDLE)
log('ARQUIVO FINAL: ',ZIP.name)
for d in summary:
 for c in CONDITIONS:
  s=summary[d]['by_condition'][c]
  log(d,c,'estrutura:',str(s['S']['k'])+'/'+str(s['n']))
