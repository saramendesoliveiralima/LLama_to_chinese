# ============================================================
# P13 / SWWC-BNF — QLoRA (1800 palavras, 3600 instrucoes)
# UMA CELULA Kaggle. Requer em Add Input:
#   Dataset P13 já montado no Kaggle em /kaggle/input; aceita pastas extraídas.
# GPU T4 e Secret HF_TOKEN com acesso a Llama 3 8B Instruct.
# XGrammar NAO treina: aplicar na avaliacao comparativa depois.
# IMPORTANTE: para preservar checkpoints entre sessoes, use Kaggle Save Version/Output.
# Os ZIPs de backup dentro de /kaggle/working nao sao automaticamente persistentes.
# ============================================================
import os, sys, gc, json, zipfile, hashlib, subprocess, importlib.util
from pathlib import Path
from collections import Counter

def info(*xs): print('[P13 SWWC]', *xs, flush=True)
def digest(b): return hashlib.sha256(b).hexdigest()
def records(b): return [json.loads(t) for t in b.decode('utf-8').splitlines() if t.strip()]

NAME = 'P13_SWWC_1800_20261211'
BASE = 'meta-llama/Meta-Llama-3-8B-Instruct'  # Mesma versao do P09 original para isolar efeito dos dados
TRAIN_HASH = 'a173e426cfdf6a3dd44c5820dedebc214279f1fbaf29e3dfc70b9431b3c1746a'
VAL_HASH = 'fecd7e4b2b24ab4bf6090e660498f61a60a62eba632f93045c16441aaa81b451'
OUT = Path('/kaggle/working') / NAME
ARCHIVE = Path('/kaggle/working') / (NAME + '_TREINAMENTO_COMPLETO.zip')
SEED = 20261211

# Busca os dados tanto nos arquivos ZIP como em pastas extraídas pelo Kaggle.
# Não depende do nome do ZIP nem do nome da pasta do dataset.
trainbytes = valbytes = mb = None
vistos = []
for base_dir in ('/kaggle/input', '/kaggle/working'):
    if not Path(base_dir).exists():
        continue
    for root, dirs, files in os.walk(base_dir):
        dirs[:] = [d for d in dirs if not d.startswith('.') and d not in ('checkpoints', 'adapter_final', '.cache')]
        if len(Path(root).relative_to(base_dir).parts) > 6:
            dirs[:] = []
            continue
        for fn in files:
            path = Path(root)/fn
            if fn.lower().endswith('.zip'):
                vistos.append(str(path))
                try:
                    with zipfile.ZipFile(path) as z:
                        names = set(z.namelist())
                        for name in sorted(names):
                            if not name.endswith('train_instrucoes.jsonl'):
                                continue
                            prefix=name[:-len('train_instrucoes.jsonl')]
                            vname=prefix+'val_instrucoes.jsonl'
                            mname=prefix+'MANIFESTO.json'
                            if vname not in names or mname not in names:
                                continue
                            t=z.read(name); v=z.read(vname)
                            if digest(t)==TRAIN_HASH and digest(v)==VAL_HASH:
                                trainbytes,valbytes,mb=t,v,z.read(mname)
                                info('DADOS ENCONTRADOS NO ZIP:',path)
                                break
                except (OSError,zipfile.BadZipFile,RuntimeError):
                    pass
            elif fn=='train_instrucoes.jsonl':
                vpath=path.with_name('val_instrucoes.jsonl')
                mpath=path.with_name('MANIFESTO.json')
                if vpath.is_file() and mpath.is_file():
                    t=path.read_bytes();v=vpath.read_bytes()
                    if digest(t)==TRAIN_HASH and digest(v)==VAL_HASH:
                        trainbytes,valbytes,mb=t,v,mpath.read_bytes()
                        info('DADOS ENCONTRADOS EM PASTA:',root)
            if trainbytes is not None:
                break
        if trainbytes is not None:
            break
    if trainbytes is not None:
        break

if trainbytes is None:
    info('ARQUIVOS ZIP VISIVEIS:',vistos[:50])
    raise FileNotFoundError(
        'Os dados P13 nao estao visiveis para esta sessao, ou sao de outra versao. '
        'No Kaggle, use Add Input e selecione o dataset contendo '
        'P13_SWWC_DADOS_1800_TREINO_100_VALIDACAO.zip. '
        'O nome do arquivo pode ser diferente, mas seu conteudo deve corresponder aos hashes do P13.'
    )
tr=records(trainbytes);va=records(valbytes)
assert len(tr)==3600 and len(va)==200
assert len(set(x['item'] for x in tr))==1800
assert len(set(x['item'] for x in va))==100
assert not (set(x['item'] for x in tr)&set(x['item'] for x in va))
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'MANIFESTO.json').write_bytes(mb)
(OUT/'train_instrucoes.jsonl').write_bytes(trainbytes)
(OUT/'val_instrucoes.jsonl').write_bytes(valbytes)
info('DADOS CONFERIDOS: 1800 palavras de treino, 100 palavras de validacao (as mesmas do P09 anterior).')
# Dependencias ausentes apenas; evita alteracoes arbitrarias do Kaggle.
for mod, pkg in [('bitsandbytes','bitsandbytes'),('peft','peft'),('accelerate','accelerate')]:
    if importlib.util.find_spec(mod) is None:
        info('Instalando dependencia:',pkg)
        subprocess.check_call([sys.executable,'-m','pip','install','-q',pkg])
import torch
from torch.utils.data import Dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
                          Trainer, TrainingArguments, TrainerCallback, set_seed)
from transformers.trainer_utils import get_last_checkpoint
from peft import (LoraConfig, get_peft_model, prepare_model_for_kbit_training)
from IPython.display import display, FileLink
import inspect

assert torch.cuda.is_available(), 'Ative GPU T4 no Kaggle.'
info('GPU:',torch.cuda.get_device_name(0))
TOKEN=os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
if not TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        TOKEN=UserSecretsClient().get_secret('HF_TOKEN')
    except Exception: pass
assert TOKEN, 'Configure o Secret HF_TOKEN no Kaggle.'
set_seed(SEED)

tok=AutoTokenizer.from_pretrained(BASE,token=TOKEN,use_fast=True)
tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = 'right'
eot = tok.convert_tokens_to_ids('<|eot_id|>')
assert isinstance(eot,int) and eot >= 0 and eot != tok.unk_token_id
SYSTEM=('Analyze Chinese word morphology using the SWWC-BNF expressions and '
        'operator labels specified in the task. Follow exactly the requested output '
        'format; do not explain your answer.')

class Corp(Dataset):
    def __init__(self, raw):
        self.items=[]
        for j, row in enumerate(raw):
            ctx=[{'role':'system','content':SYSTEM},
                 {'role':'user','content':row['prompt']}]
            head=tok.apply_chat_template(ctx,tokenize=False,add_generation_prompt=True)
            ids_head=tok(head,add_special_tokens=False)['input_ids']
            ids_ans=tok(row['response'],add_special_tokens=False)['input_ids']+[eot]
            whole=ids_head+ids_ans
            assert 2 <= len(ids_ans) and len(whole)<=512,(j,len(whole),row['item'])
            self.items.append({'input_ids':whole,
                               'attention_mask':[1]*len(whole),
                               'labels':[-100]*len(ids_head)+ids_ans})
    def __getitem__(self,i):return self.items[i]
    def __len__(self):return len(self.items)

def pad(batch):
    k=max(len(t['input_ids']) for t in batch)
    return {key:torch.tensor([r[key]+[p]*(k-len(r[key])) for r in batch],dtype=torch.long)
            for key,p in [('input_ids',tok.pad_token_id),
                          ('attention_mask',0),('labels',-100)]}

trainset=Corp(tr); valset=Corp(va)
info('Tokenizacao concluida: treino=',len(trainset),'validacao=',len(valset))

adir=OUT/'adapter_final'; metpath=OUT/'metricas.json'; ckp=OUT/'checkpoints'
def pack_archive():
    tmp=Path(str(ARCHIVE)+'.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and 'checkpoints' not in p.parts:
                z.write(p,p.relative_to(OUT.parent))
    os.replace(tmp,ARCHIVE)

if (adir/'adapter_model.safetensors').exists() and metpath.exists():
    m=json.loads(metpath.read_text())
    assert m['train_sha256']==TRAIN_HASH, 'Adaptador anterior pertence a outros dados.'
    info('P13 ja concluido, nao repetir treinamento.')
    if not ARCHIVE.exists():pack_archive()
else:
    gc.collect();torch.cuda.empty_cache()
    info('Carregando modelo-base Llama 3 8B original em 4 bits...')
    model_kwargs={'token':TOKEN,'device_map':{'':0},
                  'quantization_config':BitsAndBytesConfig(
                     load_in_4bit=True,bnb_4bit_quant_type='nf4',
                     bnb_4bit_compute_dtype=torch.float16,
                     bnb_4bit_use_double_quant=True),
                  'attn_implementation':'eager','low_cpu_mem_usage':True}
    model_kwargs['dtype' if 'dtype' in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters else 'torch_dtype']=torch.float16
    model=AutoModelForCausalLM.from_pretrained(BASE,**model_kwargs)
    model.config.use_cache=False
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={'use_reentrant':False})
    model=get_peft_model(model,LoraConfig(
        r=16,lora_alpha=32,lora_dropout=0.05,bias='none',task_type='CAUSAL_LM',
        target_modules=['q_proj','k_proj','v_proj','o_proj',
                        'gate_proj','up_proj','down_proj']))
    info('Parametros LoRA treinaveis:',sum(x.numel() for x in model.parameters() if x.requires_grad))

    class SavePerEpoch(TrainerCallback):
        def on_save(self,args,state,control,**kwargs):
            info('Backup no passo',state.global_step,'epoca',state.epoch)
            kwargs['model'].save_pretrained(str(adir),safe_serialization=True)
            tok.save_pretrained(str(adir))
            (OUT/'progresso.json').write_text(json.dumps({
                'global_step':state.global_step,'epoch':state.epoch,
                'history':state.log_history},ensure_ascii=False,indent=2))
            pack_archive()
            info('Backup ZIP:',ARCHIVE)
            return control

    kw=dict(output_dir=str(ckp),num_train_epochs=2,
            per_device_train_batch_size=1,per_device_eval_batch_size=1,
            gradient_accumulation_steps=8,learning_rate=5e-5,
            lr_scheduler_type='cosine',warmup_steps=27,
            optim='paged_adamw_8bit',fp16=True,bf16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False},
            save_strategy='steps',save_steps=200,save_total_limit=2,
            load_best_model_at_end=True,metric_for_best_model='eval_loss',
            greater_is_better=False,logging_steps=20,logging_first_step=True,
            report_to='none',remove_unused_columns=False,
            dataloader_pin_memory=False,seed=SEED,data_seed=SEED,
            max_grad_norm=0.3)
    k_eval='eval_strategy' if 'eval_strategy' in inspect.signature(TrainingArguments).parameters else 'evaluation_strategy'
    kw[k_eval]='steps'
    kw['eval_steps']=200
    # Registro desta execucao: 450 passos de otimizacao em 2 epocas.
    # warmup_steps=27 corresponde a 6% de 450 passos realizados.
    # O numero real de passos depende do lote global efetivo do ambiente;
    # nao presumir 900 ao descrever o treinamento realizado.
    assert 'warmup_ratio' not in kw and 'warump_ratio' not in kw
    assert kw['warmup_steps'] == 27
    args=TrainingArguments(**kw)
    trainer=Trainer(model=model,args=args,train_dataset=trainset,eval_dataset=valset,
                    data_collator=pad,callbacks=[SavePerEpoch()])
    last=get_last_checkpoint(str(ckp)) if ckp.is_dir() else None
    if last:info('Retomando checkpoint:',last)
    info('INICIANDO P13 SWWC AMPLIADO: 2 epocas, checkpoint e backup a cada 200 passos.')
    result=trainer.train(resume_from_checkpoint=last)
    best=trainer.state.best_model_checkpoint
    info('Melhor checkpoint conforme eval_loss:',best)
    model.save_pretrained(str(adir),safe_serialization=True)
    tok.save_pretrained(str(adir))
    m={'experiment':'P13','model':NAME,'base':BASE,'train_sha256':TRAIN_HASH,
       'validation_sha256':VAL_HASH,'train_items':1800,'val_items':100,
       'train_instructions':3600,'val_instructions':200,
       'epochs':2,'steps':trainer.state.global_step,
       'train_loss':float(result.training_loss),
       'best_model_checkpoint':best,'best_metric':trainer.state.best_metric,
       'history':trainer.state.log_history,
       'warning':'Novos exemplos sao parse+decode; mudam a mistura de tarefas. Auditoria externa T2-T5 pendente. XGrammar nao usado no treino.'}
    metpath.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
    pack_archive()
    info('TREINAMENTO P13 CONCLUIDO. Avaliar com os mesmos 200 prompts do original.')
    del trainer,model
    gc.collect();torch.cuda.empty_cache()

assert ARCHIVE.is_file()
info('ARQUIVO FINAL:',ARCHIVE, 'MB:',round(ARCHIVE.stat().st_size/1048576,1))
display(FileLink(str(ARCHIVE)))
