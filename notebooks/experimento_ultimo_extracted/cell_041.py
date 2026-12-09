# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 41


# ============================================================
# P09 / SWWC-BNF — QLoRA (1000 palavras, 2000 instrucoes)
# UMA CELULA Kaggle. Requer em Add Input:
#   XS_BNF_P09_P10_dados_auditados.zip (gerado neste chat)
# GPU T4 e Secret HF_TOKEN com acesso a Llama 3 8B Instruct.
# XGrammar NAO treina: aplicar na avaliacao comparativa depois.
# ============================================================
import os, sys, gc, json, zipfile, hashlib, subprocess, importlib.util
from pathlib import Path
from collections import Counter

def info(*xs): print('[P09 SWWC]', *xs, flush=True)
def digest(b): return hashlib.sha256(b).hexdigest()
def records(b): return [json.loads(t) for t in b.decode('utf-8').splitlines() if t.strip()]

NAME = 'XS_BNF_P09_SWWC'
BASE = 'meta-llama/Meta-Llama-3-8B-Instruct'
TRAIN_HASH = '33ebd066e4b777b4c2f08c7414b4e522daa6be20a8a7578c6e2b78022240c0aa'
VAL_HASH = 'fecd7e4b2b24ab4bf6090e660498f61a60a62eba632f93045c16441aaa81b451'
NOTE = 'SWWC/NOTA_METODOLOGICA_AVALIACAO_ARTIGO.md'
OUT = Path('/kaggle/working') / NAME
ARCHIVE = Path('/kaggle/working') / (NAME + '.zip')
SEED = 20261204
info('Localizando conjunto de dados SWWC auditado...')

# Kaggle pode montar ZIP original ou a pasta ja extraida.
trainbytes = valbytes = mb = noteb = None
where = None
for root in ('/kaggle/input', '/kaggle/working'):
    if not os.path.isdir(root): continue
    for parent, folders, files in os.walk(root, followlinks=False):
        d = len(Path(parent).relative_to(root).parts)
        if d >= 6: folders[:] = []
        folders[:] = [x for x in folders if x not in ('.cache','checkpoints', 'adapter_final')]
        if trainbytes is not None: break
        for name in files:
            p = Path(parent) / name
            if name.endswith('.zip') and 'P09_P10' in name:
                try:
                    with zipfile.ZipFile(p) as z:
                        if 'SWWC/train_instrucoes.jsonl' not in z.namelist(): continue
                        t = z.read('SWWC/train_instrucoes.jsonl')
                        v = z.read('SWWC/val_instrucoes.jsonl')
                        if digest(t) != TRAIN_HASH or digest(v) != VAL_HASH: continue
                        trainbytes, valbytes = t, v
                        mb, noteb = z.read('manifesto.json'), z.read(NOTE)
                        where = str(p)
                        break
                except (OSError, zipfile.BadZipFile, KeyError): pass
            elif name == 'train_instrucoes.jsonl' and Path(parent).name == 'SWWC':
                vpath = Path(parent) / 'val_instrucoes.jsonl'
                mpath = Path(parent).parent / 'manifesto.json'
                npath = Path(parent).parent / NOTE
                if not (vpath.is_file() and mpath.is_file() and npath.is_file()): continue
                t, v = p.read_bytes(), vpath.read_bytes()
                if digest(t) != TRAIN_HASH or digest(v) != VAL_HASH: continue
                trainbytes, valbytes = t, v
                mb, noteb = mpath.read_bytes(), npath.read_bytes()
                where = str(Path(parent).parent)
                break
    if trainbytes is not None: break
assert trainbytes is not None, ('Adicione XS_BNF_P09_P10_dados_auditados.zip em '
                                'Kaggle > Add Input; versao esperada nao localizada.')
manifest = json.loads(mb)
tr = records(trainbytes); va = records(valbytes)
assert len(tr) == 2000 and len(va) == 200, 'Tamanho inesperado do corpus'
assert len({x['item'] for x in tr}) == 1000, 'Nao ha 1000 palavras independentes no treino'
assert len({x['item'] for x in va}) == 100, 'Nao ha 100 palavras independentes na validacao'
assert not ({x['item'] for x in tr} & {x['item'] for x in va}), 'Vazamento treino/validacao'
assert manifest['domains']['SWWC']['train_items'] == 1000
assert manifest['domains']['SWWC']['train_groups']['PRA'] == 2
assert manifest['domains']['SWWC']['validation_groups'].get('PRA', 0) == 0
assert manifest['domains']['SWWC']['eligible_groups'].get('RED2', 0) == 0
info('Dados validados em',where)
info('Treinamento: 1000 palavras / 2000 instrucoes. Validacao: 100 palavras / 200 instrucoes.')
info('IMPORTANTE: PRA = 2 (nenhum na validacao); RED2 = 0. Nota preservada.')

OUT.mkdir(parents=True,exist_ok=True)
(OUT / 'manifesto_original.json').write_bytes(mb)
(OUT / 'nota_metodologica_artigo.md').write_bytes(noteb)
(OUT / 'treino_sha256.txt').write_text(digest(trainbytes)+'\n')
(OUT / 'val_sha256.txt').write_text(digest(valbytes)+'\n')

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
    info('P09 ja concluido, nao repetir treinamento.')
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
            info('Backup ao final da epoca',state.epoch)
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
            lr_scheduler_type='cosine',warmup_ratio=0.03,
            optim='paged_adamw_8bit',fp16=True,bf16=False,
            gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False},
            save_strategy='epoch',save_total_limit=2,
            load_best_model_at_end=True,metric_for_best_model='eval_loss',
            greater_is_better=False,logging_steps=20,logging_first_step=True,
            report_to='none',remove_unused_columns=False,
            dataloader_pin_memory=False,seed=SEED,data_seed=SEED,
            max_grad_norm=0.3)
    k_eval='eval_strategy' if 'eval_strategy' in inspect.signature(TrainingArguments).parameters else 'evaluation_strategy'
    kw[k_eval]='epoch'
    args=TrainingArguments(**kw)
    trainer=Trainer(model=model,args=args,train_dataset=trainset,eval_dataset=valset,
                    data_collator=pad,callbacks=[SavePerEpoch()])
    last=get_last_checkpoint(str(ckp)) if ckp.is_dir() else None
    if last:info('Retomando checkpoint:',last)
    info('INICIANDO P09: 2 epocas com validacao e backup por epoca.')
    result=trainer.train(resume_from_checkpoint=last)
    best=trainer.state.best_model_checkpoint
    info('Melhor checkpoint conforme eval_loss:',best)
    model.save_pretrained(str(adir),safe_serialization=True)
    tok.save_pretrained(str(adir))
    m={'model':NAME,'base':BASE,'train_sha256':TRAIN_HASH,
       'validation_sha256':VAL_HASH,'train_items':1000,'val_items':100,
       'train_instructions':2000,'val_instructions':200,
       'epochs':2,'steps':trainer.state.global_step,
       'train_loss':float(result.training_loss),
       'best_model_checkpoint':best,'best_metric':trainer.state.best_metric,
       'history':trainer.state.log_history,
       'warning':'PRA apenas 2 no treino, 0 na validacao; RED2 sem exemplos explicitos. Ver nota metodologica. XGrammar nao usado no treino.'}
    metpath.write_text(json.dumps(m,ensure_ascii=False,indent=2),encoding='utf8')
    pack_archive()
    info('TREINAMENTO P09 CONCLUIDO. Adapte apenas depois de avaliar.')
    del trainer,model
    gc.collect();torch.cuda.empty_cache()

assert ARCHIVE.is_file()
info('ARQUIVO FINAL:',ARCHIVE, 'MB:',round(ARCHIVE.stat().st_size/1048576,1))
display(FileLink(str(ARCHIVE)))
