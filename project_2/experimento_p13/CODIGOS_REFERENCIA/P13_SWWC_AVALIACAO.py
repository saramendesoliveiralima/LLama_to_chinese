# -*- coding: utf-8 -*-
"""
P13 SWWC — gerar pacote COMPLETO, autonomo e auditavel.
O treinamento ja foi concluido; ESTE CODIGO NAO TREINA.
Entrada: ZIP de treinamento P13 (Add Input) e, se possivel, dataset original
com train_gold.jsonl/val_gold.jsonl.
Saida: 400 inferencias (200 livres e 200 com XGrammar),
predictions.jsonl, scores.json, config, dados, adaptador LoRA,
tokenizador e registros de treinamento em UM ZIP.
Comparacao cientifica P09 x P13 fica para codigo separado.
O conjunto de validacao e o mesmo do P09, nao e T2-T5.
"""
import os,sys,gc,json,re,csv,io,zipfile,hashlib,subprocess,importlib.util
import inspect,math,unicodedata,time,shutil,base64,zlib
from pathlib import Path
from collections import Counter,defaultdict

BASE='meta-llama/Meta-Llama-3-8B-Instruct'
P13_TRAIN_SHA='a173e426cfdf6a3dd44c5820dedebc214279f1fbaf29e3dfc70b9431b3c1746a'
VAL_SHA='fecd7e4b2b24ab4bf6090e660498f61a60a62eba632f93045c16441aaa81b451'
P13_TRAIN_ROOT=Path('/kaggle/working/P13_SWWC_1800_20261211')
P13_TRAIN_ZIP=Path('/kaggle/working/P13_SWWC_1800_20261211_TREINAMENTO_COMPLETO.zip')
OUT=Path('/kaggle/working/P13_SWWC_AVALIACAO_FINAL')
OUT.mkdir(parents=True,exist_ok=True)
PRED=OUT/'predictions.jsonl'
FINAL=Path('/kaggle/working/P13_SWWC_RESULTADO_COMPLETO.zip')
PARTIAL=Path('/kaggle/working/P13_SWWC_AVALIACAO_PARCIAL.zip')
CONDITIONS=('p13_free','p13_xgrammar')
MAX_NEW_TOKENS=512
SEED=20261206
SAVE_EVERY=10
SYSTEM=('Analyze Chinese word morphology using the SWWC-BNF expressions and '
        'operator labels specified in the task. Follow exactly the requested output '
        'format; do not explain your answer.')

def log(*args):print('[P13 AVALIACAO]',*args,flush=True)
def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def jload_lines(data):
    if isinstance(data,bytes):data=data.decode('utf-8')
    return [json.loads(x) for x in data.splitlines() if x.strip()]
def atomic_json(path,value):
    tmp=Path(str(path)+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    os.replace(tmp,path)
def wilson(k,n):
    if not n:return [None,None]
    z=1.96;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    wid=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)/den
    return [round(max(0,mid-wid),6),round(min(1,mid+wid),6)]
def mcnemar(a,b):
    assert len(a)==len(b)
    only_a=sum(x and not y for x,y in zip(a,b))
    only_b=sum(y and not x for x,y in zip(a,b))
    n=only_a+only_b
    p=min(1.,2*sum(math.comb(n,i)*(0.5**n) for i in range(min(only_a,only_b)+1))) if n else 1.
    return {'n':len(a),'A_only':only_a,'B_only':only_b,'p_exact_two_sided':p}

# Referencia historica do P09: P09_COMPARATIVO/predictions.jsonl, 800 registros.
# Conteudo compactado: indice, palavra, tarefa, SHA do prompt/gold e 4 acertos (0/1).
# A matriz nunca reescreve nem altera o resultado historico.
P09_REF_B64=(
    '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'
)
ref=json.loads(zlib.decompress(base64.b64decode(P09_REF_B64)).decode('utf-8'))
assert len(ref['items'])==200
assert tuple(ref['conds'])==('base_free','base_xgrammar','qlora_free','qlora_xgrammar')
assert ref['source_p09_predictions_sha256']=='b9fcd3d92d014e2ec3c3c02583690032cf7afd41af895c5f0b273a37a7991707'
REF_BY_INDEX={r['i']:r for r in ref['items']}
assert len(REF_BY_INDEX)==200

# O P13 pode estar na sessao atual ou em um dataset do Kaggle salvo apos o treino.
# Nao aceitar por engano o adaptador antigo do P09.
def find_p13_adapter():
    candidates=[P13_TRAIN_ROOT/'adapter_final']
    roots=(Path('/kaggle/input'),Path('/kaggle/working'))
    for root in roots:
        if not root.exists():continue
        for p in root.rglob('adapter_config.json'):
            if ('P13' in str(p).upper() or 'p13' in str(p)) and p.parent.name=='adapter_final':
                candidates.append(p.parent)
    for path in candidates:
        met=path.parent/'metricas.json'
        if not (path/'adapter_config.json').is_file() or not (path/'adapter_model.safetensors').is_file():
            continue
        if not met.is_file():continue
        m=json.loads(met.read_text(encoding='utf-8'))
        if m.get('experiment')!='P13' or m.get('train_sha256')!=P13_TRAIN_SHA:
            continue
        conf=json.loads((path/'adapter_config.json').read_text(encoding='utf-8'))
        assert conf.get('base_model_name_or_path')==BASE, 'O adaptador usa outra versao do Llama.'
        return path,m
    return None,None
adapter,training_metrics=find_p13_adapter()
if adapter is None:
    # Se o usuario anexou o ZIP como input, o Kaggle pode nao te-lo extraido.
    for root in (Path('/kaggle/input'),Path('/kaggle/working')):
        if not root.exists():continue
        for p in root.rglob(P13_TRAIN_ZIP.name):
            if p==FINAL:continue
            try:
                with zipfile.ZipFile(p) as z:
                    pref='P13_SWWC_1800_20261211/'
                    needed=(pref+'adapter_final/adapter_config.json',
                            pref+'adapter_final/adapter_model.safetensors',
                            pref+'metricas.json')
                    if not all(n in z.namelist() for n in needed):continue
                    dest=OUT/'P13_ADAPTER_EXTRAIDO'
                    dest.mkdir(exist_ok=True)
                    for n in z.namelist():
                        if n in needed or n.startswith(pref+'adapter_final/'):
                            if n.endswith('/'):continue
                            target=(dest/n[len(pref):]).resolve()
                            assert target.is_relative_to(dest.resolve()),'Nome inseguro dentro do ZIP'
                            target.parent.mkdir(parents=True,exist_ok=True)
                            with z.open(n) as src,open(target,'wb') as dst:shutil.copyfileobj(src,dst)
                    adapter,training_metrics=find_p13_adapter()
                    if adapter is None:
                        # arquivo extraido esta em OUT e e reconhecido por scan.
                        adapter=dest/'adapter_final'
                        training_metrics=json.loads((dest/'metricas.json').read_text())
                        conf=json.loads((adapter/'adapter_config.json').read_text())
                        assert training_metrics.get('experiment')=='P13'
                        assert training_metrics.get('train_sha256')==P13_TRAIN_SHA
                        assert conf.get('base_model_name_or_path')==BASE
                    break
            except (OSError,zipfile.BadZipFile):continue
            if adapter is not None:break
        if adapter is not None:break
assert adapter is not None, (
 'Adaptador final P13 nao localizado. Execute esta avaliacao APOS o treino concluir; '
 'na mesma sessao Kaggle o diretorio P13_SWWC_1800_20261211/adapter_final aparece em /kaggle/working. '
 'Em outra sessao, adicione o dataset do resultado P13 em Add Input.')
log('ADAPTADOR P13:',adapter)
log('PASSOS DE TREINO CONCLUIDOS:',training_metrics.get('steps'))

# Validação: sempre a MESMA versao auditada de 100 palavras / 200 prompts.
val_bytes=None
sources=[]
for root in (Path('/kaggle/input'),Path('/kaggle/working')):
    if not root.exists():continue
    for p in root.rglob('val_instrucoes.jsonl'):
        if 'P13' not in str(p).upper() and 'P09-SWWC-AMPLIADO' not in str(p).upper() and 'p09-swwc-ampliado' not in str(p):
            continue
        data=p.read_bytes();sources.append(str(p))
        if sha(data)==VAL_SHA:val_bytes=data;log('VALIDACAO P13:',p);break
    if val_bytes is not None:break
if val_bytes is None and (P13_TRAIN_ROOT/'val_instrucoes.jsonl').is_file():
    d=(P13_TRAIN_ROOT/'val_instrucoes.jsonl').read_bytes()
    if sha(d)==VAL_SHA:val_bytes=d
assert val_bytes is not None, ('Validacao original P13 nao localizada. Pastas examinadas: '+repr(sources[:8]))
validation=jload_lines(val_bytes)
assert len(validation)==200
assert Counter(r['task'] for r in validation)=={'parse':100,'decode':51,'validity':49}
for i,r in enumerate(validation):
    old=REF_BY_INDEX[i]
    assert r['item']==old['item'] and r['task']==old['task']
    assert sha(r['prompt'].encode('utf-8'))==old['prompt_sha'], 'Prompt diferente da avaliacao P09'
    assert sha(r['response'].encode('utf-8'))==old['gold_sha'], 'Gabarito diferente do P09'
log('VALIDACAO EXATAMENTE IGUAL AO P09: 200/200 prompts, respostas e ordem conferidos.')

# OPERADORES e ARIDADES originais extraidos da base P09 (fixos para comparabilidade).
AR={
 'CO-ANT/':{2},'CO-CAT/':{2},'CO-SEQ/':{2},'CO-SYN/':{2},'CO/':{2},
 'DC/':{2},'DISJ/':{2},'MH-ADV/':{2},'MH-ATT/':{2},'MH-CLS/':{2},
 'MH-LOC/':{2},'MH-SIM/':{2},'MH/':{2},'PRA/':{1},'PRE/':{2},
 'RC/':{2},'RED-DEG/':{1},'RED-DIST/':{1},'RED-KIN/':{1},
 'RED-TRY/':{1},'RED/':{1},'REP/':{2},'SUF/':{2},'VO/':{2}}
RX=re.compile(r'([A-Za-z][A-Za-z0-9-]*[/‡])<')
FW={i:chr(i-0xFEE0) for i in range(0xFF01,0xFF5F)}
FW[0x3000]=' '
def normalize(s):
    return re.sub(r'\s+','',unicodedata.normalize('NFC',str(s)).translate(FW)).replace('(','<').replace(')','>')
HAN=r'[\u3400-\u9fff\U00020000-\U0002a6df\u2e80-\u2eff\uf900-\ufaff]'
HAN_FULL=re.compile(HAN+r'{1,8}\Z')
def parse_tree(expr):
    expr=normalize(expr)
    def node(i):
        m=RX.match(expr,i)
        if m:
            op=m.group(1);i=m.end();kids=[]
            while True:
                kid,i=node(i);kids.append(kid)
                if i>=len(expr):raise ValueError('Estrutura incompleta')
                if expr[i]=='>':i+=1;break
                if expr[i]!=',':raise ValueError('Separador invalido')
                i+=1
            if len(kids) not in AR.get(op,set()):raise ValueError('Aridade nao catalogada')
            return (op,kids),i
        j=i
        while j<len(expr) and expr[j] not in ',<>':j+=1
        leaf=expr[i:j]
        if not (HAN_FULL.fullmatch(leaf) or re.fullmatch('[A-Za-z]{2}',leaf)):
            raise ValueError('Folha invalida')
        return leaf,j
    tree,pos=node(0)
    if pos!=len(expr) or isinstance(tree,str):raise ValueError('Raiz invalida')
    return tree

def score(raw,row,hit_limit):
    # Scorer exatamente alinhado ao P09. Nao atribui credito parcial ao exact.
    task=row['task'];target=row['item'];gold=row['response']
    lines=[x.strip() for x in raw.split('</think>')[-1].splitlines() if x.strip()]
    result={'extracted':'','S':None,'C':None,'J':None,'F':0,'exact':0,
            'D':int(hit_limit),'error_type':'unparsed'}
    if task=='parse':
        candidate=next((x for x in lines if re.match(r'^\S+\s*=\s*\S+',x)),None)
        if not candidate:return result
        lhs,expr=[x.strip() for x in candidate.split('=',1)]
        result['extracted']=candidate
        try:parse_tree(expr)
        except ValueError:
            result['error_type']='bad_structure';return result
        result['F']=int(HAN_FULL.fullmatch(lhs) is not None)
        result['C']=int(lhs==target)
        result['S']=int(normalize(expr)==normalize(gold.split('=',1)[1]))
        result['exact']=int(bool(result['S'] and result['C']))
        result['error_type']='' if result['exact'] else 'different_expression_or_word'
    elif task=='decode':
        candidate=next((x for x in lines if HAN_FULL.fullmatch(x)),None)
        if not candidate:return result
        result['extracted']=candidate;result['F']=1
        result['C']=int(candidate==gold);result['exact']=result['C']
        result['error_type']='' if result['exact'] else 'different_word'
    elif task=='validity':
        candidate=next((x for x in lines if re.fullmatch(r'(VALID|INVALID)\s*;\s*(.+)',x,re.I)),None)
        if not candidate:return result
        label,corr=[x.strip() for x in candidate.split(';',1)]
        correct_label,correct_corr=[x.strip() for x in gold.split(';',1)]
        if corr!='-':
            try:parse_tree(corr)
            except ValueError:
                result['error_type']='bad_correction';return result
        result['extracted']=candidate;result['F']=1
        result['J']=int(label.upper()==correct_label)
        result['S']=int(normalize(corr)==normalize(correct_corr))
        result['exact']=int(bool(result['J'] and result['S']))
        result['error_type']='' if result['exact'] else 'wrong_judgment_or_correction'
    result['D']=int(bool(hit_limit) or
              (len(raw)>80 and any(raw.count(q)>=3 for q in (raw[:20],raw[10:30]))) or
              (len(raw)>90 and row['prompt'] in raw))
    return result

for row in validation:
    if row['task']=='parse':
        lhs,expr=row['response'].split('=',1)
        assert lhs.strip()==row['item'] and HAN_FULL.fullmatch(lhs.strip())
        parse_tree(expr)
    elif row['task']=='decode':
        assert HAN_FULL.fullmatch(row['response'])
    else:
        lab,corr=[s.strip() for s in row['response'].split(';',1)]
        assert lab in ('VALID','INVALID')
        if corr!='-':parse_tree(corr)

source_signature=sha(json.dumps({'base':BASE,'adapter':file_sha(adapter/'adapter_model.safetensors'),
    'validation':VAL_SHA,'conditions':CONDITIONS,'seed':SEED,
    'max_tokens':MAX_NEW_TOKENS,'reference_sha':ref['source_p09_predictions_sha256'],
    'version':'P13_pacote_completo_v2'},sort_keys=True).encode('utf-8'))
CONFIG={'experiment':'P13_SWWC_RESULTADO_COMPLETO',
 'signature':source_signature,'base':BASE,'train_sha256':P13_TRAIN_SHA,
 'val_sha256':VAL_SHA,'adapter_sha256':file_sha(adapter/'adapter_model.safetensors'),
 'p09_validation_reference_sha256':ref['source_p09_predictions_sha256'],
 'n_validation':len(validation),'n_expected':400,'conditions':list(CONDITIONS),
 'no_training':True,'model_base':BASE,'max_new_tokens':MAX_NEW_TOKENS,
 'seed':SEED,'decoding':'greedy; do_sample=False; temperature=0 (deterministico)',
 'status':'exploratorio; mesmas 100 palavras do P09; nao e T2-T5',
 'warning':'P13 ampliou dados e modificou a mistura das tarefas parse/decode; efeito nao atribuivel somente ao N.'}
if (OUT/'config.json').is_file():
    assert json.loads((OUT/'config.json').read_text())['signature']==source_signature, (
        'Resultados de outro modelo encontrados. Nao misturar duas rodadas; use outra pasta de saida.')
atomic_json(OUT/'config.json',CONFIG)

# P09 e usado SOMENTE para verificar que os 200 prompts/golds sao identicos.
# Nao incluir resultados historicos nem comparacao no pacote cientifico P13.
def summarize(rows):
    lookup={(r['index'],r['condition']):r for r in rows}
    assert len(lookup)==len(rows), 'Predicoes duplicadas'
    result={'run':'P13_SWWC','status':'COMPLETO' if len(rows)==400 else 'PARCIAL',
            'completed':len(rows),'expected':400,'conditions':{}}
    for cond in CONDITIONS:
        sr=[lookup[(i,cond)] for i in range(200) if (i,cond) in lookup]
        k=sum(r['exact'] for r in sr)
        info={'correct':k,'n':len(sr),'accuracy':k/len(sr) if sr else None,
              'wilson_95':wilson(k,len(sr)),
              'F_n':sum(r['F'] for r in sr),'D_n':sum(r['D'] for r in sr),
              'by_task':{}}
        for task in ('parse','decode','validity'):
            rr=[r for r in sr if r['task']==task]
            ok=sum(r['exact'] for r in rr)
            info['by_task'][task]={'correct':ok,'n':len(rr),
                'accuracy':ok/len(rr) if rr else None,
                'wilson_95':wilson(ok,len(rr)),
                'F_n':sum(r['F'] for r in rr),'D_n':sum(r['D'] for r in rr)}
        result['conditions'][cond]=info
    if len(rows)==400:
        result['within_P13_mcnemar']=mcnemar(
            [lookup[(i,'p13_free')]['exact'] for i in range(200)],
            [lookup[(i,'p13_xgrammar')]['exact'] for i in range(200)])
    atomic_json(OUT/'scores.json',result)
    with (OUT/'respostas_por_item.csv').open('w',encoding='utf-8-sig',newline='') as f:
        cols=['index','condition','task','item','gold','extracted','exact','S','C','J','F','D','n_tokens','hit_limit']
        wr=csv.DictWriter(f,fieldnames=cols)
        wr.writeheader()
        for r in sorted(rows,key=lambda x:(x['condition'],x['index'])):
            wr.writerow({col:r.get(col) for col in cols})
    return result

def source_training_zip():
    possible=[P13_TRAIN_ZIP]
    for root in (Path('/kaggle/input'),Path('/kaggle/working')):
        if root.exists():
            possible.extend(root.rglob(P13_TRAIN_ZIP.name))
    for p in possible:
        if p.is_file() and p!=FINAL:
            with zipfile.ZipFile(p) as z:
                names=z.namelist()
                if ('P13_SWWC_1800_20261211/adapter_final/adapter_model.safetensors' in names
                   and 'P13_SWWC_1800_20261211/train_instrucoes.jsonl' in names
                   and 'P13_SWWC_1800_20261211/val_instrucoes.jsonl' in names):
                    return p
    return None

def get_source_data_files():
    # Preserva opcionalmente os golds detalhados originais; os golds da avaliacao
    # tambem estao no campo response de val_instrucoes e nas predições.
    matches={}
    for root in (Path('/kaggle/input'),Path('/kaggle/working')):
        if not root.exists():continue
        for p in root.rglob('MANIFESTO.json'):
            parent=p.parent
            if ('p09-swwc-ampliado-1800' not in str(parent).lower()
                and 'p13_swwc_dados' not in str(parent).lower()
                and 'P13_SWWC_AMPLIADO' not in str(parent).upper()):
                continue
            for name in ('train_gold.jsonl','val_gold.jsonl','novos_gold.jsonl'):
                q=parent/name
                if q.is_file():
                    matches[name]=q
    return matches

def backup(status):
    # Checkpoint leve durante a inferencia; pacote final inclui TODOS
    # os arquivos do treinamento, sem duplicar checkpoints intermediarios.
    complete=(status=='completo')
    destination=FINAL if complete else PARTIAL
    tmp=Path(str(destination)+'.tmp')
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as dst:
        for file in sorted(OUT.iterdir()):
            if file.is_file() and file.suffix!='.tmp':
                dst.write(file,'P13_SWWC_COMPLETO/avaliacao/'+file.name)
        if complete:
            source=source_training_zip()
            if source is not None:
                with zipfile.ZipFile(source) as src:
                    for member in src.infolist():
                        if member.is_dir():continue
                        name=member.filename
                        if not name.startswith('P13_SWWC_1800_20261211/'):continue
                        rel=name[len('P13_SWWC_1800_20261211/'):]
                        if not rel or '..' in Path(rel).parts:continue
                        with src.open(member) as f:
                            dst.writestr('P13_SWWC_COMPLETO/treinamento/'+rel,f.read())
            else:
                source_dirs=[P13_TRAIN_ROOT,adapter.parent]
                for folder in source_dirs:
                    if not (folder/'train_instrucoes.jsonl').is_file():continue
                    if not (folder/'val_instrucoes.jsonl').is_file():continue
                    for f in sorted(folder.rglob('*')):
                        if f.is_file():
                            rel=f.relative_to(folder)
                            dst.write(f,'P13_SWWC_COMPLETO/treinamento/'+str(rel))
                    break
                else:
                    raise FileNotFoundError(
                        'O ZIP original de treinamento nao esta disponivel e a '
                        'pasta extraida nao contem todos os dados. Adicione o '
                        'P13_SWWC_1800_20261211_TREINAMENTO_COMPLETO.zip em Add Input.')
            for name,path in sorted(get_source_data_files().items()):
                dst.write(path,'P13_SWWC_COMPLETO/dados_adicionais/'+name)
            dst.writestr('P13_SWWC_COMPLETO/LEIA_PRIMEIRO.txt',
                'P13 — SWWC ampliado, pacote completo\n\n'
                'treinamento/: adaptador PEFT QLoRA, tokenizador, dados, manifesto, metricas.\n'
                'avaliacao/: predictions.jsonl (400 respostas individuais), scores.json, '
                'config.json, respostas_por_item.csv.\n'
                'dados_adicionais/: golds originais, quando presentes no Add Input.\n'
                'Modelo base: meta-llama/Meta-Llama-3-8B-Instruct (pesos nao incluidos).\n'
                'Comparacao P09 vs P13: executar separadamente.\n'
                'Avaliacao exploratoria: mesmas 100 palavras de validacao do P09; '
                'nao substituir por protocolo T2-T5.\n')
    os.replace(tmp,destination)
    log('PACOTE',status,':',destination)

rows=[]
if PRED.is_file():
    rows=jload_lines(PRED.read_bytes())
finished=set()
for r in rows:
    assert r.get('signature')==source_signature,'Checkpoint de outro modelo'
    assert r['condition'] in CONDITIONS and 0<=r['index']<200
    i=r['index'];assert r['item']==validation[i]['item'] and r['prompt']==validation[i]['prompt']
    assert (i,r['condition']) not in finished,'Duplicacao de predicao'
    finished.add((i,r['condition']))
log('INFERENCIAS JA CONCLUIDAS:',len(rows),'/400')
if len(rows)==400:
    result=summarize(rows);backup('completo')
    log('AVALIACAO JA CONCLUIDA; nao executar novamente')
else:
    for mod,pkg in (('bitsandbytes','bitsandbytes'),('peft','peft'),
                    ('accelerate','accelerate'),('xgrammar','xgrammar==0.2.9')):
        if importlib.util.find_spec(mod) is None:
            log('Instalando:',pkg)
            subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
    import torch
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
    from peft import PeftModel
    import xgrammar as xgr
    from xgrammar.contrib.hf import LogitsProcessor as XGrammarProcessor
    assert torch.cuda.is_available(),'Ative GPU Tesla T4 para a avaliacao'
    TOKEN=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    if not TOKEN:
        try:
            from kaggle_secrets import UserSecretsClient
            TOKEN=UserSecretsClient().get_secret('HF_TOKEN')
        except Exception:pass
    assert TOKEN,'Habilite o secret HF_TOKEN no Kaggle'
    log('GPU:',torch.cuda.get_device_name(0))
    set_seed(SEED)
    tok=AutoTokenizer.from_pretrained(BASE,token=TOKEN,use_fast=True)
    tok.pad_token=tok.pad_token or tok.eos_token
    EOS=[tok.eos_token_id]
    eot=tok.convert_tokens_to_ids('<|eot_id|>')
    if isinstance(eot,int) and eot>=0 and eot not in EOS:EOS.append(eot)
    model_kw={'token':TOKEN,'device_map':{'':0},'low_cpu_mem_usage':True,
       'attn_implementation':'eager','quantization_config':BitsAndBytesConfig(
         load_in_4bit=True,bnb_4bit_quant_type='nf4',
         bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)}
    model_kw['dtype' if 'dtype' in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else 'torch_dtype']=torch.float16
    gc.collect();torch.cuda.empty_cache()
    log('CARREGANDO Llama 3 8B + adaptador P13: inferencia, SEM TREINAR')
    base=AutoModelForCausalLM.from_pretrained(BASE,**model_kw)
    model=PeftModel.from_pretrained(base,str(adapter),adapter_name='P13',is_trainable=False)
    model.eval()
    VOCAB=model.get_output_embeddings().weight.shape[0]
    compiler=xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(
       tok,vocab_size=VOCAB,stop_token_ids=EOS))
    ARITIES=sorted({n for nums in AR.values() for n in nums})
    def make_grammar(task,target=''):
        lines=[r'han ::= [\u3400-\u9fff\U00020000-\U0002a6df\u2e80-\u2eff\uf900-\ufaff]',
               r'leaf ::= han{1,8} | [A-Za-z] [A-Za-z]']
        for n in ARITIES:
            ops=sorted(op for op,nums in AR.items() if n in nums)
            lines.append('op'+str(n)+' ::= '+' | '.join(json.dumps(op,ensure_ascii=False) for op in ops))
        for depth in range(7):
            child='leaf' if depth==0 else 'expr'+str(depth-1)
            roots=[]
            for n in ARITIES:
                roots.append('op'+str(n)+' "<" '+(' "," '.join([child]*n))+' ">"')
            lines.append('expr'+str(depth)+' ::= '+' | '.join(['leaf']+roots))
            lines.append('tree'+str(depth)+' ::= '+' | '.join(roots))
        if task=='parse':root=json.dumps(target+' = ',ensure_ascii=False)+' tree6'
        elif task=='decode':root='han{1,8}'
        elif task=='validity':root='"VALID; -" | "INVALID; " tree6'
        else:raise ValueError(task)
        return 'root ::= '+root+'\n'+'\n'.join(lines)+'\n'
    COMPILED={}
    # Mesma gramatica do P09. Exige os 200 golds aceitaveis antes de inferir.
    for task in ('parse','decode','validity'):
        targets=sorted({r['item'] for r in validation if r['task']=='parse'}) if task=='parse' else ['']
        for target in targets:
            key=(task,target)
            COMPILED[key]=compiler.compile_grammar(make_grammar(*key))
    for row in validation:
        key=(row['task'],row['item'] if row['task']=='parse' else '')
        mat=xgr.GrammarMatcher(COMPILED[key])
        assert mat.accept_string(row['response']) and mat.is_completed(),('Gold nao aceito',row['item'])
    log('Gramaticas P09 conferidas com 200/200 respostas esperadas.')

    def infer(i,condition):
        row=validation[i]
        key=(row['task'],row['item'] if row['task']=='parse' else '')
        prompt=tok.apply_chat_template([
            {'role':'system','content':SYSTEM},{'role':'user','content':row['prompt']}],
            tokenize=False,add_generation_prompt=True)
        tensors=tok(prompt,return_tensors='pt',add_special_tokens=False).to('cuda:0')
        opts={'do_sample':False,'num_beams':1,'max_new_tokens':MAX_NEW_TOKENS,
              'pad_token_id':tok.eos_token_id,'eos_token_id':EOS,'use_cache':True}
        if condition.endswith('xgrammar'):
            opts['logits_processor']=[XGrammarProcessor(COMPILED[key])]
        start=time.time()
        with torch.inference_mode():generated=model.generate(**tensors,**opts)
        new=generated[0,tensors['input_ids'].shape[1]:]
        raw=tok.decode(new,skip_special_tokens=True,clean_up_tokenization_spaces=False)
        hit_limit=bool(new.numel()>=MAX_NEW_TOKENS and int(new[-1]) not in EOS)
        obj={'signature':source_signature,'index':i,'condition':condition,
           'task':row['task'],'item':row['item'],'prompt':row['prompt'],
           'gold':row['response'],'raw_output':raw,
           'n_tokens':int(new.numel()),'hit_limit':hit_limit,
           'time_s':round(time.time()-start,2)}
        obj.update(score(raw,row,hit_limit))
        return obj

    for condition in CONDITIONS:
        log('AVALIANDO',condition)
        for i in range(200):
            if (i,condition) in finished:continue
            rec=infer(i,condition)
            with PRED.open('a',encoding='utf-8') as f:
                f.write(json.dumps(rec,ensure_ascii=False)+'\n')
                f.flush();os.fsync(f.fileno())
            rows.append(rec);finished.add((i,condition))
            if len(rows)%SAVE_EVERY==0:
                summarize(rows)
                backup('parcial')
                log('PROGRESSO',len(rows),'/400','ultimo:',condition,i,'exato:',rec['exact'])
    assert len(rows)==400
    result=summarize(rows)
    backup('completo')
    log('CONCLUIDO: 400/400 inferencias P13.')

for name,stats in result['conditions'].items():
    if stats['n']==200:
        log(name,':',stats['correct'],'/200; geracao:',stats['by_task']['parse']['correct'],'/100')
if result.get('within_P13_mcnemar'): log('McNemar interno P13 livre vs XGrammar:', result['within_P13_mcnemar'])
log('RESULTADOS:',OUT/'scores.json')
log('PACOTE COMPLETO P13:',FINAL)
from IPython.display import display,FileLink
display(FileLink(str(FINAL)))
