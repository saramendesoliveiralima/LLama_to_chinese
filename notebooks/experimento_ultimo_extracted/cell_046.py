# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 46


# ==============================================================
# XS-BNF v0.1 DRAFT — DIAGNOSTICO T3 P09/SWWC + P10/SWPC
# UMA CELULA PARA KAGGLE. NAO TREINA, NAO ALTERA ADAPTADORES.
# Usa os mesmos inputs ja vinculados no notebook anterior:
#   p09-e-p10 (ambos adapters), xs-bnf-v01-preparacao-1,
#   xs-bnf-p09-p10-dados-auditados.
# GPU T4; Internet on; Kaggle Secret HF_TOKEN.
# 40 itens parse (A01-A22 e B01-B18), 3 formulacoes (EN-B/ZH/PT),
# 4 condicoes por formulacao: base/P09-P10, livres/XGrammar.
# Total 480 novas respostas. SALVE O ZIP FINAL FORA DA SESSAO.
# ==============================================================
import os, sys, re, json, gc, time, math, csv, hashlib, zipfile, shutil, subprocess, importlib.util, inspect, unicodedata
from pathlib import Path
from collections import defaultdict, Counter

BASE='meta-llama/Meta-Llama-3-8B-Instruct'
ROOT=Path('/kaggle/input')
OUT=Path('/kaggle/working/XS_BNF_DIAGNOSTICO_T3_V2')
ZIP=Path('/kaggle/working/XS_BNF_DIAGNOSTICO_T3_V2.zip')
OUT.mkdir(parents=True,exist_ok=True)
SEED=20261204
MAX_NEW_TOKENS=512
BACKUP_EVERY=8
PRED=OUT/'predictions.jsonl'
ADAPTER_HASH={
  'P09':'03b8c1f66bf197b839152463228ff9f4a00d5b58ec8b9d4aaa40507508b793ce',
  'P10':'10fbec7ea8b776b31eea53c06d7ea1ea94bfafe775d6de6e6ff93fc3dd625f58'}
TEST_HASH='2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641'
GOLD_HASH='a2134b1408c1d45242cee3e41e7b0c013d3b3e64ff0500dbb162b6430bec31f3'
CONDITIONS=('base_free','qlora_free','base_xgrammar','qlora_xgrammar')

def log(*args):
 print('[DIAGNOSTICO T3]',*args,flush=True)

def sha(b):
 return hashlib.sha256(b).hexdigest()

def hashfile(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''):
   h.update(chunk)
 return h.hexdigest()

def jl(b):
 return [json.loads(x) for x in b.decode('utf8').splitlines() if x.strip()]

def backup():
 tmp=Path(str(ZIP)+'.tmp')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for p in sorted(OUT.rglob('*')):
   if p.is_file() and '_adaptadores' not in p.parts:
    z.write(p,p.relative_to(OUT.parent))
 os.replace(tmp,ZIP)

def find_blob(filename,expected=None):
 for p in ROOT.rglob(filename):
  if p.is_file():
   b=p.read_bytes()
   if expected is None or sha(b)==expected:
    return b
 for p in ROOT.rglob('*.zip'):
  try:
   with zipfile.ZipFile(p) as z:
    for name in z.namelist():
     if name==filename or name.endswith('/'+filename):
      b=z.read(name)
      if expected is None or sha(b)==expected:
       return b
  except (OSError,zipfile.BadZipFile,KeyError):
   pass
 raise FileNotFoundError('Nao encontrado em Add Input: '+filename)

def adapter_path(key):
 expected=ADAPTER_HASH[key]
 for p in ROOT.rglob('adapter_model.safetensors'):
  if p.stat().st_size==167832240 and hashfile(p)==expected:
   assert (p.parent/'adapter_config.json').exists()
   log(key,'adaptador encontrado:',str(p))
   return p.parent

 dest=OUT/'_adaptadores'/key
 dest.mkdir(parents=True,exist_ok=True)
 for p in ROOT.rglob('*.zip'):
  if key.lower() not in str(p).lower():
   continue
  try:
   with zipfile.ZipFile(p) as z:
    for n in z.namelist():
     if not n.endswith('/adapter_model.safetensors') or z.getinfo(n).file_size!=167832240:
      continue
     with z.open(n) as src,open(dest/'adapter_model.safetensors','wb') as dst:
      shutil.copyfileobj(src,dst)
     if hashfile(dest/'adapter_model.safetensors')!=expected:
      continue
     cfg=n.rsplit('/',1)[0]+'/adapter_config.json'
     (dest/'adapter_config.json').write_bytes(z.read(cfg))
     log(key,'adaptador extraido do ZIP:',str(p))
     return dest
  except (OSError,KeyError,zipfile.BadZipFile):
   pass
 raise FileNotFoundError('Adicione o adaptador '+key+' em Add Input; nao e necessario retreinar.')

log('Conferindo arquivos do protocolo e adaptadores...')

P=[x for x in jl(find_blob('prompts_sem_gabarito.jsonl',TEST_HASH))
   if x['tarefa']=='Parse' and x['phrasing'] in ('EN-B','ZH','PT')
   and (re.fullmatch(r'A(?:0[1-9]|1[0-9]|2[0-2])',x['source_id'])
        or re.fullmatch(r'B(?:0[1-9]|1[0-8])',x['source_id']))]

G={g['id']:g for g in jl(find_blob('itens_76_gold_DRAFT.jsonl',GOLD_HASH))}

assert len(P)==120 and len({x['source_id'] for x in P})==40,('prompts:',len(P))

A={d:{part:jl(find_blob(f'{d}/{part}_gold.jsonl')) for part in ('train','val')}
   for d in ('SWPC','SWWC')}

assert all(len(A[d]['train'])==1000 and len(A[d]['val'])==100 for d in A)

assert all(not({x['item'] for x in P if x['tipo']==d} &
                {r['target'] for part in A[d].values() for r in part}) for d in A),'Vazamento exato'

ADAPTER={'P09':adapter_path('P09'),'P10':adapter_path('P10')}

log('120 perguntas T3 confirmadas: 40 alvos x 3 formulacoes. 480 geracoes programadas.')

# Inferir aridades das bases originais do professor.
RX=re.compile(r'([A-Za-z][A-Za-z0-9-]*[/‡]?)<')
ARITIES={d:defaultdict(set) for d in A}

for d in A:
 for part in A[d].values():
  for rec in part:
   formula=rec['expr']
   for m in RX.finditer(formula):
    pos=m.end()
    level=0
    commas=0
    while pos<len(formula):
     c=formula[pos]
     if c=='<':
      level+=1
     elif c=='>':
      if level==0:
       break
      level-=1
     elif c==',' and level==0:
      commas+=1
     pos+=1
    assert pos<len(formula),(d,rec['target'],formula)
    ARITIES[d][m.group(1)].add(commas+1)

# Operadores previstos no protocolo, ausentes ou raros no corpus.
ARITIES['SWWC']['RED2/'].add(2)
ARITIES['SWWC']['TRY/'].add(2)
ARITIES['SWWC']['REP/'].add(2)
ARITIES['SWWC']['PRA/'].add(1)
ARITIES['SWWC']['CO/'].add(2)
ARITIES['SWWC']['MH/'].add(2)

# MH e MH-CLS nao sao tratados como equivalentes.
for d in A:
 log(d,'operadores distintos:',len(ARITIES[d]),
     '| unarios:',sum(1 in v for v in ARITIES[d].values()),
     '| binarios:',sum(2 in v for v in ARITIES[d].values()),
     '| ternarios:',sum(3 in v for v in ARITIES[d].values()))

# ------------------------------------------------------------
# VERIFICADOR INDEPENDENTE DE EXPRESSOES SWPC/SWWC
# ------------------------------------------------------------
HAN_RE=re.compile(r'[\u3400-\u9fff\U00020000-\U0002a6df]+\Z')
FW={ord(chr(v)):chr(v-0xFEE0) for v in range(0xFF01,0x5F)}
FW[0x3000]=' '

def norm(s):
 s=unicodedata.normalize('NFC',str(s)).translate(FW)
 return re.sub(r'\s+','',s).replace('(','<').replace(')','>')

def parse_tree(s,d):
 s=norm(s)
 if d=='SWWC' and s=='LEX':
  return ('LEX',[])

 def node(i):
  m=RX.match(s,i)
  if m:
   op=m.group(1)
   i=m.end()
   kids=[]
   while True:
    a,i=node(i)
    kids.append(a)
    if i>=len(s):
     raise ValueError('truncated')
    if s[i]=='>':
     i+=1
     break
    if s[i]!=',':
     raise ValueError('separator')
    i+=1
   if len(kids) not in ARITIES[d].get(op,set()):
    raise ValueError('wrong_arity_or_operator')
   return (op,kids),i

  j=i
  while j<len(s) and s[j] not in ',<>':
   j+=1
  leaf=s[i:j]
  if not leaf or not HAN_RE.fullmatch(leaf):
   raise ValueError('bad_leaf')
  return leaf,j

 tree,end=node(0)
 if end!=len(s) or isinstance(tree,str):
  raise ValueError('root_or_trailing')
 return tree

def leaves(tree):
 if isinstance(tree,str):
  return [] if tree=='LEX' else [tree]
 return [z for child in tree[1] for z in leaves(child)]

def rootop(tree):
 return tree[0] if isinstance(tree,tuple) else tree

def output(raw):
 for line in raw.split('</think>')[-1].splitlines():
  line=line.strip()
  if re.match(r'^\S+\s*=\s*\S+',line):
   return line
 return ''

def score(raw,expected,target,domain):
 got=output(raw)
 gname,gexpr=expected.split('=',1)
 true_tree=parse_tree(gexpr,domain)

 result={
  'extracted':got,'F':0,'S':0,'exact':0,
  'target_copy':0,'root_operator_correct':0,
  'leaf_sequence_correct':0,'leaf_multiset_correct':0,
  'error_type':'missing_or_nonstandard'
 }

 if not got:
  return result

 name,sep,formula=norm(got).partition('=')
 result['target_copy']=int(bool(sep) and name==norm(target))
 if not sep:
  return result

 try:
  pred_tree=parse_tree(formula,domain)
 except Exception:
  result['error_type']='invalid_expression'
  return result

 result['F']=1
 result['root_operator_correct']=int(rootop(pred_tree)==rootop(true_tree))
 result['leaf_sequence_correct']=int(leaves(pred_tree)==leaves(true_tree))
 result['leaf_multiset_correct']=int(Counter(leaves(pred_tree))==Counter(leaves(true_tree)))
 result['S']=int(norm(formula)==norm(gexpr))
 result['exact']=int(bool(result['S'] and result['target_copy']))

 if result['exact']:
  result['error_type']='correct'
 elif not result['target_copy']:
  result['error_type']='wrong_target_name'
 elif not result['root_operator_correct']:
  result['error_type']='wrong_root_operator'
 elif not result['leaf_multiset_correct']:
  result['error_type']='wrong_components'
 elif not result['leaf_sequence_correct']:
  result['error_type']='order_or_orientation'
 else:
  result['error_type']='recursive_structure_or_suboperator'

 return result

for g in [G[p['source_id']] for p in P]:
 parse_tree(g['gold_rascunho'],g['tipo'])

# ------------------------------------------------------------
# DEPENDENCIAS
# ------------------------------------------------------------
for mod,pkg in [
 ('bitsandbytes','bitsandbytes'),
 ('peft','peft'),
 ('accelerate','accelerate'),
 ('xgrammar','xgrammar==0.2.9')
]:
 if importlib.util.find_spec(mod) is None:
  log('Instalando',pkg)
  subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])

import torch,transformers,xgrammar as xgr
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
from peft import PeftModel
from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
from IPython.display import FileLink,display

assert torch.cuda.is_available(),'Ative Tesla T4 em Settings.'

gc.collect()
torch.cuda.empty_cache()
free,total=torch.cuda.mem_get_info(0)
log('GPU:',torch.cuda.get_device_name(0),'livre:',round(free/2**30,2),'GiB')
assert free>8*2**30,'GPU ocupada: reinicie a sessao antes desta celula.'

TOKEN=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
if not TOKEN:
 try:
  from kaggle_secrets import UserSecretsClient
  TOKEN=UserSecretsClient().get_secret('HF_TOKEN')
 except Exception:
  pass

assert TOKEN,'Configure Secret HF_TOKEN no Kaggle.'
set_seed(SEED)

tok=AutoTokenizer.from_pretrained(BASE,token=TOKEN,use_fast=True)
tok.pad_token=tok.pad_token or tok.eos_token

END=[tok.eos_token_id]
eot=tok.convert_tokens_to_ids('<|eot_id|>')
if isinstance(eot,int) and eot>=0 and eot not in END:
 END.append(eot)

log('Carregando Llama original 4 bits (somente inferencia)...')

kwargs=dict(
 token=TOKEN,
 device_map={'':0},
 low_cpu_mem_usage=True,
 attn_implementation='eager',
 quantization_config=BitsAndBytesConfig(
  load_in_4bit=True,
  bnb_4bit_quant_type='nf4',
  bnb_4bit_compute_dtype=torch.float16,
  bnb_4bit_use_double_quant=True
 )
)

dtype_key='dtype' if 'dtype' in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else 'torch_dtype'
kwargs[dtype_key]=torch.float16

model=AutoModelForCausalLM.from_pretrained(BASE,**kwargs)
model=PeftModel.from_pretrained(
 model,str(ADAPTER['P09']),adapter_name='P09',is_trainable=False
)
model.load_adapter(
 str(ADAPTER['P10']),adapter_name='P10',is_trainable=False
)
model.eval()

# ------------------------------------------------------------
# XGRAMMAR ESTRITO POR ARIDADE
# ------------------------------------------------------------
vocab_out=int(model.get_output_embeddings().weight.shape[0])
compiler=xgr.GrammarCompiler(
 xgr.TokenizerInfo.from_huggingface(
  tok,vocab_size=vocab_out,stop_token_ids=END
 )
)
assert vocab_out>=len(tok)

COMPILED={}
EBNF={}
HANCLASS='[\u3400-\u9fff\U00020000-\U0002a6df]+'

def ebnf(domain,target):
 op_rules=[]
 alternatives=[]

 for n,rule in ((1,'unary'),(2,'binary'),(3,'ternary')):
  opts=sorted(
   op for op,ar in ARITIES[domain].items() if n in ar
  )
  if not opts:
   continue

  op_rules.append(
   rule+' ::= '+' | '.join(
    json.dumps(o,ensure_ascii=False) for o in opts
   )
  )
  alternatives.append(
   rule+' "<" '+(' "," '.join(['arg']*n))+' ">"'
  )

 if domain=='SWWC':
  alternatives.append('"LEX"')

 return '\n'.join([
  'root ::= '+json.dumps(target+' = ',ensure_ascii=False)+' tree',
  'tree ::= '+' | '.join(alternatives),
  'arg ::= leaf | tree',
  'leaf ::= '+HANCLASS,
  *op_rules
 ])+'\n'

for s in sorted({(p['tipo'],p['item']) for p in P}):
 grammar=ebnf(*s)
 compiled=compiler.compile_grammar(grammar)

 source_id=next(
  p['source_id'] for p in P
  if (p['tipo'],p['item'])==s
 )
 expected=s[1]+' = '+G[source_id]['gold_rascunho']

 matcher=xgr.GrammarMatcher(compiled)
 assert matcher.accept_string(expected) and matcher.is_completed(),(
  'gold not accepted:',s
 )

 COMPILED[s]=compiled
 EBNF[s]=grammar

# Controle negativo: SUF exige dois componentes.
negative=xgr.GrammarMatcher(COMPILED[('SWWC','跳舞')])
assert not negative.accept_string('跳舞 = SUF/<SU>'),(
 'Gramatica permissiva: rejeicao falhou.'
)

(OUT/'gramaticas.ebnf.txt').write_text(
 '\n\n'.join(
  '### '+str(k)+'\n'+v for k,v in EBNF.items()
 ),
 encoding='utf8'
)

log('XGrammar: 40 gramaticas compiladas; gabaritos aceitos e teste negativo rejeitado.')

# ------------------------------------------------------------
# CONFIGURACAO REPRODUTIVEL
# ------------------------------------------------------------
SYSTEM={
 'SWPC':'Analyze Chinese character composition using SWPC-BNF. Reply only in the requested exact format, without explanations.',
 'SWWC':'Analyze Chinese word morphology using SWWC-BNF. Reply only in the requested exact format, without explanations.'
}

CONFIG={
 'revision':'T3-DIAGNOSTICO-V2',
 'base':BASE,
 'test_sha':TEST_HASH,
 'gold_sha':GOLD_HASH,
 'adapter_sha':ADAPTER_HASH,
 'test_status':'DRAFT_NAO_OFICIAL',
 'scope':'A01-A22 B01-B18; EN-B ZH PT; 4 conditions',
 'generation':'greedy',
 'max_new_tokens':MAX_NEW_TOKENS,
 'seed':SEED,
 'system':SYSTEM,
 'xgrammar_version':getattr(xgr,'__version__','unknown'),
 'transformers_version':transformers.__version__
}

SIGNATURE=sha(
 json.dumps(CONFIG,ensure_ascii=False,sort_keys=True).encode('utf8')
)
CONFIG['signature']=SIGNATURE

cfg=OUT/'config.json'
if cfg.exists():
 assert json.loads(cfg.read_text())['signature']==SIGNATURE,(
  'Configuracao alterada'
 )

cfg.write_text(
 json.dumps(CONFIG,ensure_ascii=False,indent=2),
 encoding='utf8'
)

(OUT/'LIMITACOES_ARTIGO.md').write_text(
 '# Notas metodologicas — diagnostico T3\n'
 '- Protocolo v0.1 e gabaritos DRAFT, sem equivalencias oficiais.\n'
 '- T3 reutiliza os mesmos alvos lexicais de T2; formulacoes nao sao observacoes independentes.\n'
 '- O nome da palavra/caractere e explicitamente informado na pergunta; XGrammar fixa esse prefixo somente na geracao guiada. Nao interpretar target_copy como identificacao de caractere.\n'
 '- PRA tem 2 casos no treinamento SWWC; RED2 nao tem exemplos diretos nessa base.\n'
 '- Rotulos MH e MH-CLS sao distintos; sem conversao automatica.\n'
 '- Comparacoes entre as quatro condicoes deste diagnostico sao pareadas, mas nao comparar causalmente com a rodada EN-A anterior, cujo system prompt era diferente.\n'
 '- Os intervalos e testes formais por categoria dependem de maior n, verificacao dos golds e conjunto congelado.\n',
 encoding='utf8'
)

# ------------------------------------------------------------
# INFERENCIA E BACKUP
# ------------------------------------------------------------
CASES=[(p,c) for p in P for c in CONDITIONS]

previous=jl(PRED.read_bytes()) if PRED.exists() else []
assert all(r['signature']==SIGNATURE for r in previous)

DONE={(r['item_id'],r['condition']) for r in previous}
assert len(DONE)==len(previous),'Predicoes duplicadas'

log('Ja registradas:',len(DONE),'de',len(CASES))

def infer(p,c):
 domain=p['tipo']
 target=p['item']
 trained=c.startswith('qlora')

 if trained:
  model.set_adapter('P10' if domain=='SWPC' else 'P09')

 messages=[
  {'role':'system','content':SYSTEM[domain]},
  {'role':'user','content':p['prompt']}
 ]

 chat=tok.apply_chat_template(
  messages,tokenize=False,add_generation_prompt=True
 )
 inp=tok(
  chat,return_tensors='pt',add_special_tokens=False
 ).to('cuda:0')

 args={
  'max_new_tokens':MAX_NEW_TOKENS,
  'do_sample':False,
  'num_beams':1,
  'use_cache':True,
  'pad_token_id':tok.eos_token_id,
  'eos_token_id':END
 }

 if c.endswith('xgrammar'):
  args['logits_processor']=[
   XGrammarProcessor(COMPILED[(domain,target)])
  ]

 start=time.time()
 error=''

 try:
  with torch.inference_mode():
   if trained:
    out=model.generate(**inp,**args)
   else:
    with model.disable_adapter():
     out=model.generate(**inp,**args)

  ids=out[0,inp['input_ids'].shape[1]:]

  raw=tok.decode(
   ids,
   skip_special_tokens=True,
   clean_up_tokenization_spaces=False
  )

  hit_limit=bool(
   len(ids)>=MAX_NEW_TOKENS and int(ids[-1]) not in END
  )
  n_tokens=int(ids.numel())

 except Exception as exc:
  raw=''
  hit_limit=False
  n_tokens=0
  error=type(exc).__name__+': '+str(exc)[:400]
  log('AVISO: falha de inferencia',p['item_id'],c,error)

 gold=target+' = '+G[p['source_id']]['gold_rascunho']

 rec={
  'signature':SIGNATURE,
  'item_id':p['item_id'],
  'source_id':p['source_id'],
  'domain':domain,
  'condition':c,
  'phrasing':p['phrasing'],
  'set':p['set'],
  'target':target,
  'gold_DRAFT':gold,
  'root_gold_operator':rootop(
   parse_tree(G[p['source_id']]['gold_rascunho'],domain)
  ),
  'prompt':p['prompt'],
  'raw_output':raw,
  'error':error,
  'n_tokens':n_tokens,
  'hit_limit':hit_limit,
  'time_s':round(time.time()-start,2)
 }

 rec.update(score(raw,gold,target,domain))
 return rec

nnew=0

try:
 for p,c in CASES:
  key=(p['item_id'],c)

  if key in DONE:
   continue

  r=infer(p,c)

  with PRED.open('a',encoding='utf8') as f:
   f.write(json.dumps(r,ensure_ascii=False)+'\n')
   f.flush()

  DONE.add(key)
  nnew+=1

  if nnew%BACKUP_EVERY==0:
   backup()
   log(
    'Salvas:',len(DONE),'/',len(CASES),
    'ZIP:',ZIP
   )

except BaseException:
 backup()
 log('Execucao interrompida; ZIP parcial:',ZIP)
 raise

# ------------------------------------------------------------
# METRICAS E COMPARACOES PAREADAS
# ------------------------------------------------------------
R=jl(PRED.read_bytes())
assert len(R)==len(CASES)

def wilson(k,n):
 if not n:
  return None

 z=1.96
 p=k/n
 den=1+z*z/n
 cent=(p+z*z/(2*n))/den
 mar=z*math.sqrt(
  p*(1-p)/n+z*z/(4*n*n)
 )/den

 return [
  round(max(0,cent-mar),4),
  round(min(1,cent+mar),4)
 ]

def stat(rows):
 ans={'n':len(rows)}

 for key in (
  'exact','S','F','target_copy',
  'root_operator_correct','leaf_multiset_correct'
 ):
  k=sum(int(r[key]) for r in rows)
  n=len(rows)

  ans[key]={
   'k':k,
   'n':n,
   'rate':round(k/n,4) if n else None,
   'wilson95':wilson(k,n)
  }

 ans['error_types']=dict(
  Counter(r['error_type'] for r in rows)
 )
 ans['generation_exceptions']=sum(
  bool(r['error']) for r in rows
 )
 return ans

def mcnemar(rows,cond_a,cond_b,metric='S'):
 a={r['item_id']:r for r in rows if r['condition']==cond_a}
 b={r['item_id']:r for r in rows if r['condition']==cond_b}
 common=set(a)&set(b)

 n10=sum(
  a[k][metric]==1 and b[k][metric]==0 for k in common
 )
 n01=sum(
  a[k][metric]==0 and b[k][metric]==1 for k in common
 )
 n=n10+n01

 if n:
  k=min(n10,n01)
  p=min(
   1.,
   2*sum(math.comb(n,i) for i in range(k+1))/2**n
  )
 else:
  p=1.0

 return {
  'items_pareados':len(common),
  'a_certo_b_errado':n10,
  'a_errado_b_certo':n01,
  'mcnemar_exato_p':round(p,6),
  'nota':'exploratorio; itens/gabaritos DRAFT'
 }

SUMMARY={}

for d in ('SWPC','SWWC'):
 sub=[r for r in R if r['domain']==d]

 SUMMARY[d]={
  'by_condition':{
   c:stat([r for r in sub if r['condition']==c])
   for c in CONDITIONS
  },

  'by_phrasing':{
   ph:{
    c:stat([
     r for r in sub
     if r['phrasing']==ph and r['condition']==c
    ])
    for c in CONDITIONS
   }
   for ph in ('EN-B','ZH','PT')
  },

  'by_operator':{
   op:{
    c:stat([
     r for r in sub
     if r['root_gold_operator']==op
     and r['condition']==c
    ])
    for c in CONDITIONS
   }
   for op in sorted({
    r['root_gold_operator'] for r in sub
   })
  },

  'paired_tests':{
   ph:{
    'qlora_vs_base_free':mcnemar(
     [r for r in sub if r['phrasing']==ph],
     'base_free','qlora_free'
    ),
    'xgrammar_effect_qlora':mcnemar(
     [r for r in sub if r['phrasing']==ph],
     'qlora_free','qlora_xgrammar'
    ),
    'xgrammar_effect_base':mcnemar(
     [r for r in sub if r['phrasing']==ph],
     'base_free','base_xgrammar'
    )
   }
   for ph in ('EN-B','ZH','PT')
  }
 }

(OUT/'scores.json').write_text(
 json.dumps(SUMMARY,ensure_ascii=False,indent=2),
 encoding='utf8'
)

with (OUT/'comparacao.csv').open(
 'w',newline='',encoding='utf-8-sig'
) as f:

 keys=[
  'item_id','domain','condition','phrasing',
  'target','root_gold_operator','gold_DRAFT',
  'extracted','S','exact','F',
  'root_operator_correct','leaf_multiset_correct',
  'target_copy','error_type','error',
  'n_tokens','hit_limit','time_s'
 ]

 w=csv.DictWriter(
  f,fieldnames=keys,extrasaction='ignore'
 )
 w.writeheader()
 w.writerows(R)

backup()

log('DIAGNOSTICO CONCLUIDO:',len(R),'respostas')

for d in SUMMARY:
 for c in CONDITIONS:
  s=SUMMARY[d]['by_condition'][c]

  log(
   d,c,
   'S=',str(s['S']['k'])+'/'+str(s['n']),
   'F=',str(s['F']['k'])+'/'+str(s['n'])
  )

log(
 'ZIP:',ZIP,
 'tamanho:',round(ZIP.stat().st_size/1024,1),'KiB'
)

display(FileLink(str(ZIP)))
