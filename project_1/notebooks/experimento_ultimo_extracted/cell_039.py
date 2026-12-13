# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 39


# ============================================================
# PILOTO 08 — SWWC / XS-BNF v0.1 — TREINO QLoRA
# Independente do P07. Nao roda outras celulas nem XGrammar.
# ============================================================

import os, re, sys, gc, json, hashlib, zipfile, subprocess, importlib.util
from pathlib import Path
from collections import Counter

def aviso(*x):
    print('[P08]', *x, flush=True)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def jsonl(b):
    return [json.loads(s) for s in b.decode('utf-8').splitlines() if s.strip()]

aviso('INICIANDO — verificando arquivos de entrada...')

BASE = 'meta-llama/Meta-Llama-3-8B-Instruct'
FONTE_SHA = '7b2176ae90248a9749ec037805c370ff17b47c786cef43c6153cef524aff2c93'
PREP_SHA = '2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641'
DIR = Path('/kaggle/working/XS_BNF_P08_SWWC')
ZIP_FINAL = Path('/kaggle/working/XS_BNF_P08_SWWC.zip')
SEED = 42

# 1. Buscar os insumos com profundidade limitada.

fonte = None
prep = None

for raiz in ('/kaggle/working', '/kaggle/input'):
    if not os.path.isdir(raiz):
        continue

    for pasta, subdirs, nomes in os.walk(raiz, followlinks=False):
        profundidade = len(Path(pasta).relative_to(raiz).parts)

        if profundidade >= 6:
            subdirs[:] = []

        subdirs[:] = [
            s for s in subdirs
            if s not in (
                '.virtual_documents',
                '.cache',
                'checkpoints',
                'adapter_final'
            )
        ]

        for nome in nomes:
            p = Path(pasta) / nome

            if nome == '02_treino_experimental_swpc_swwc.jsonl' and fonte is None:
                if sha(p.read_bytes()) == FONTE_SHA:
                    fonte = p

            if nome == 'prompts_sem_gabarito.jsonl' and prep is None:
                dados = p.read_bytes()

                if sha(dados) == PREP_SHA:
                    prep = dados

            if nome.startswith('XS_BNF_v01_preparacao') and nome.endswith('.zip') and prep is None:
                try:
                    with zipfile.ZipFile(p) as z:
                        if 'prompts_sem_gabarito.jsonl' in z.namelist():
                            dados = z.read('prompts_sem_gabarito.jsonl')

                            if sha(dados) == PREP_SHA:
                                prep = dados

                except (OSError, zipfile.BadZipFile):
                    pass

    if fonte is not None and prep is not None:
        break

assert fonte is not None, (
    'Fonte original ausente em Add Input ou SHA diferente: '
    '02_treino_experimental_swpc_swwc.jsonl'
)

assert prep is not None, (
    'Preparacao corrigida ausente em Add Input: '
    'XS_BNF_v01_preparacao (1).zip'
)

originais = jsonl(fonte.read_bytes())
testes = jsonl(prep)

assert len(testes) == 262
assert len({x['item_id'] for x in testes}) == 262

assert all(
    'gold_draft' not in t and 'check' not in t
    for t in testes
)

assert Counter(
    x.get('metadata', {}).get('tipo', 'GERAL')
    for x in originais
) == {
    'GERAL': 30,
    'SWPC': 24,
    'SWWC': 30
}

aviso('Fonte e preparacao corrigida verificadas.')

# 2. Excluir itens reservados e operadores legados
# sem equivalencia aprovada.
#
# Nao reinterpretar MH-CLS como MH
# ou RED-KIN como RED2.

RESERVADOS = {
    '看见', '吃饭', '读书',
    '打破', '桌子', '老师'
}

OPS = {'CO/', 'VO/', 'RC/', 'SUF/'}

testes_swwc = [
    x for x in testes
    if x['tipo'] == 'SWWC'
]

alvos_teste = {
    str(x['item'])
    for x in testes_swwc
}

base = []
exclusoes = []

for x in originais:
    if x.get('metadata', {}).get('tipo') != 'SWWC':
        continue

    item = str(x['metadata']['item'])

    resposta = next(
        m['content']
        for m in x['messages']
        if m['role'] == 'assistant'
    )

    partes = re.split(
        r'\s*SWWC-BNF\s*[:：]\s*',
        resposta,
        maxsplit=1
    )

    assert len(partes) == 2, (
        f'SWWC-BNF ausente: {item}'
    )

    codigo = partes[1].strip().rstrip('。').strip()

    mop = re.match(
        r'^([A-Z][A-Z-]*/)<',
        codigo
    )

    op = mop.group(1) if mop else '(indefinido)'
    motivo = None

    if item in RESERVADOS or item in alvos_teste:
        motivo = 'reservado_ao_teste'

    elif op not in OPS:
        motivo = 'operador_sem_equivalencia_aprovada'

    elif any(
        item in t['prompt']
        for t in testes_swwc
    ):
        motivo = 'palavra_incluida_no_enunciado_do_teste'

    if motivo:
        exclusoes.append({
            'item': item,
            'operador': op,
            'motivo': motivo
        })

    else:
        m = re.fullmatch(
            r'([A-Z][A-Z-]*/)<([\u3400-\u9fff]),([\u3400-\u9fff])>',
            codigo
        )

        assert m, (
            f'Formato inesperado: {item} = {codigo}'
        )

        base.append({
            'item': item,
            'codigo': codigo,
            'operador': op,
            'esquerda': m.group(2),
            'direita': m.group(3)
        })

assert len(base) == 14, (
    f'Esperados 14 itens SWWC, encontrados {len(base)}.'
)

assert Counter(x['operador'] for x in base) == {
    'CO/': 5,
    'VO/': 3,
    'RC/': 3,
    'SUF/': 3
}

aviso('Palavras SWWC para treinamento:', len(base))

aviso(
    'Operadores:',
    dict(Counter(x['operador'] for x in base))
)

aviso('Exclusoes documentadas:', len(exclusoes))

# 3. Construcao de supervisao multitarefa.
# Perguntas VALID/INVALID sem entregar a classificacao.

SISTEMA = (
    'Analyze Chinese words using the provided SWWC-BNF operator '
    'taxonomy. Follow exactly the requested format, without explanations.'
)

linhas = []

def incluir(item, tarefa, pergunta, resposta, sistema=SISTEMA):
    linhas.append({
        'messages': [
            {'role': 'system', 'content': sistema},
            {'role': 'user', 'content': pergunta},
            {'role': 'assistant', 'content': resposta}
        ],
        'metadata': {
            'tipo': 'SWWC',
            'item_treino': item,
            'tarefa': tarefa
        }
    })

for x in base:
    item, codigo = x['item'], x['codigo']

    enunciados = [
        (
            f'Analyze the structure of the Chinese word {item} '
            'in SWWC-BNF. Reply as word = formula.'
        ),
        (
            f'What SWWC-BNF formula describes the word {item}? '
            'Give only a complete assignment.'
        ),
        (
            f'请分析汉语词语「{item}」的SWWC-BNF结构。'
            '只输出“词语 = 表达式”。'
        ),
        (
            f'Escreva a estrutura SWWC-BNF da palavra chinesa {item}. '
            'Responda somente palavra = expressão.'
        )
    ]

    for p in enunciados:
        incluir(item, 'parse', p, f'{item} = {codigo}')

    incluir(
        item,
        'decode',
        (
            f'Decode the SWWC-BNF formula {codigo}. '
            'Reply with the Chinese word only.'
        ),
        item
    )

    # Mesma instrucao para positivos e negativos.

    instrucao = (
        'Is this SWWC-BNF analysis correct for the given word? '
        'Reply VALID; - or INVALID; corrected-formula. '
    )

    incluir(
        item,
        'valid',
        instrucao + f'Word: {item}. Analysis: {codigo}',
        'VALID; -'
    )

    invertido = (
        f"{x['operador']}<"
        f"{x['direita']},{x['esquerda']}>"
    )

    assert invertido != codigo

    incluir(
        item,
        'invalid',
        instrucao + f'Word: {item}. Analysis: {invertido}',
        f'INVALID; {codigo}'
    )

# Comparar operadores entre palavras do proprio treino.

mesmo = [
    (a, b)
    for i, a in enumerate(base)
    for b in base[i + 1:]
    if a['operador'] == b['operador']
]

diferente = [
    (a, b)
    for i, a in enumerate(base)
    for b in base[i + 1:]
    if a['operador'] != b['operador']
]

import random

rng = random.Random(SEED)

for iguais, pares in [
    (True, mesmo),
    (False, diferente)
]:
    assert len(pares) >= 8

    for a, b in rng.sample(pares, 8):
        incluir(
            a['item'] + '|' + b['item'],
            'comparar',
            (
                f'Give SWWC-BNF analyses for '
                f'{a["item"]} and {b["item"]}. '
                'Do their top-level operators match? '
                'Reply: formula1; formula2; YES/NO.'
            ),
            (
                f'{a["codigo"]}; {b["codigo"]}; '
                f'{"YES" if iguais else "NO"}'
            )
        )

# Manter os 30 exemplos linguísticos gerais.

for x in originais:
    if x.get('metadata', {}).get('tipo') is None:
        linhas.append({
            'messages': x['messages'],
            'metadata': {
                'tipo': 'GERAL',
                'item_treino': 'GERAL',
                'tarefa': 'linguistico'
            }
        })

assert len(linhas) == 144, (
    f'Quantidade inesperada: {len(linhas)}.'
)

assert Counter(
    x['metadata']['tarefa']
    for x in linhas
) == {
    'parse': 56,
    'decode': 14,
    'valid': 14,
    'invalid': 14,
    'comparar': 16,
    'linguistico': 30
}

assert not any(
    x['messages'][1]['content'] == t['prompt']
    for x in linhas
    for t in testes_swwc
)

aviso(
    'Instrucoes produzidas:',
    len(linhas),
    '(inclui 30 linguisticas gerais).'
)

# 4. Dependencias e tokenizer.

DIR.mkdir(parents=True, exist_ok=True)

aviso('Conferindo bibliotecas...')

for modulo, pacote in [
    ('bitsandbytes', 'bitsandbytes==0.49.0'),
    ('peft', 'peft')
]:
    if importlib.util.find_spec(modulo) is None:
        aviso('Instalando:', pacote)

        subprocess.check_call([
            sys.executable,
            '-m', 'pip', 'install', '-q', pacote
        ])

import torch

from torch.utils.data import Dataset
from kaggle_secrets import UserSecretsClient
from IPython.display import FileLink, display

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    TrainerCallback,
    set_seed
)

from transformers.trainer_utils import get_last_checkpoint

from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training
)

assert torch.cuda.is_available(), (
    'Ative GPU T4 no Kaggle.'
)

aviso('GPU:', torch.cuda.get_device_name(0))

TOKEN = (
    os.getenv('HF_TOKEN')
    or os.getenv('HUGGING_FACE_HUB_TOKEN')
)

if not TOKEN:
    try:
        TOKEN = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        pass

assert TOKEN, (
    'HF_TOKEN ausente dos Secrets do Kaggle.'
)

aviso('Carregando tokenizer...')

tok = AutoTokenizer.from_pretrained(
    BASE,
    token=TOKEN,
    use_fast=True
)

tok.pad_token = tok.pad_token or tok.eos_token
tok.padding_side = 'right'

eot = tok.convert_tokens_to_ids('<|eot_id|>')

assert (
    isinstance(eot, int)
    and eot >= 0
    and eot != tok.unk_token_id
)

# 5. Auditoria preliminar de sobreposicoes de 13 tokens.

def blocos(texto):
    ids = tok(
        texto,
        add_special_tokens=False
    )['input_ids']

    return {
        tuple(ids[i:i + 13])
        for i in range(max(0, len(ids) - 12))
    }

janelas_teste = set()

for t in testes_swwc:
    janelas_teste.update(
        blocos(t['prompt'])
    )

conflitos = [
    x for x in linhas
    if blocos(x['messages'][1]['content']) & janelas_teste
]

if conflitos:
    avisos = {
        (
            x['metadata']['item_treino'],
            x['metadata']['tarefa']
        )
        for x in conflitos
    }

    linhas = [
        x for x in linhas
        if x not in conflitos
    ]

    aviso(
        'Instrucoes removidas por coincidencia de 13 tokens:',
        len(conflitos)
    )

else:
    avisos = set()
    aviso(
        'Auditoria local: 0 coincidencias de 13 tokens nos prompts.'
    )

assert len(linhas) >= 115, (
    'Muitas instrucoes descartadas. '
    'Rever auditoria antes do treinamento.'
)

assert {x['item'] for x in base} == {
    x['metadata']['item_treino']
    for x in linhas
    if x['metadata']['tarefa'] == 'parse'
}, (
    'Um item estrutural perdeu todos os exemplos de decomposicao.'
)

# 6. Registrar dados e auditoria antes de carregar a GPU.

blob = ''.join(
    json.dumps(x, ensure_ascii=False) + '\n'
    for x in linhas
).encode('utf-8')

treino = DIR / 'train.jsonl'

if treino.is_file():
    assert treino.read_bytes() == blob, (
        'Treino salvo e treino atual diferem; '
        'nao sobrescrever.'
    )

treino.write_bytes(blob)

relatorio = {
    'piloto': 'P08',
    'dominio': 'SWWC',
    'status': 'exploratorio',
    'base_model': BASE,
    'fonte_sha256': FONTE_SHA,
    'preparacao_sha256': PREP_SHA,
    'treino_sha256': sha(blob),
    'palavras_distintas': len(base),
    'instrucoes': len(linhas),
    'operadores': dict(
        Counter(x['operador'] for x in base)
    ),
    'exclusoes': exclusoes,
    'conflitos_prompt_13_tokens': [
        list(x) for x in sorted(avisos)
    ],
    'observacoes': [
        'Gabaritos do protocolo NAO usados no treinamento.',
        'SWWC ensinado com rotulos da fonte: CO/, VO/, RC/, SUF/.',
        'Sem converter MH-CLS/ em MH/ ou RED-KIN/ em RED2/.',
        'Validade com enunciados neutros e classes balanceadas.',
        'Auditoria de corpus completo e familias estruturais pendente.',
        'Comparacoes oficiais dependem de equivalencias validadas.'
    ]
}

(DIR / 'auditoria.json').write_text(
    json.dumps(
        relatorio,
        ensure_ascii=False,
        indent=2
    ),
    encoding='utf-8'
)

aviso(
    'Treino e auditoria registrados. '
    'Instrucoes finais:',
    len(linhas)
)

aviso('SHA-256 treino:', sha(blob))

# 7. Dataset tokenizado.
# Gradientes apenas sobre a resposta do assistente.

class Dados(Dataset):

    def __init__(self, linhas):
        self.dados = []

        for i, x in enumerate(linhas):
            m = x['messages']

            pre = tok.apply_chat_template(
                m[:-1],
                tokenize=False,
                add_generation_prompt=True
            )

            ids_pre = tok(
                pre,
                add_special_tokens=False
            )['input_ids']

            ans = tok(
                m[-1]['content'],
                add_special_tokens=False
            )['input_ids'] + [eot]

            ids = ids_pre + ans

            assert (
                len(ids) <= 512
                and len(ans) > 1
            ), (i, len(ids))

            self.dados.append({
                'input_ids': ids,
                'attention_mask': [1] * len(ids),
                'labels': [-100] * len(ids_pre) + ans
            })

    def __len__(self):
        return len(self.dados)

    def __getitem__(self, i):
        return self.dados[i]

def colar(batch):
    n = max(
        len(x['input_ids'])
        for x in batch
    )

    return {
        k: torch.tensor(
            [
                x[k] + [pad] * (n - len(x[k]))
                for x in batch
            ],
            dtype=torch.long
        )

        for k, pad in [
            ('input_ids', tok.pad_token_id),
            ('attention_mask', 0),
            ('labels', -100)
        ]
    }

dados = Dados(linhas)

aviso('Dataset tokenizado:', len(dados))

# 8. Backup do adaptador ao final de cada epoca.

adaptador = DIR / 'adapter_final'
metricas = DIR / 'metricas.json'

def zipar():
    temp = ZIP_FINAL.with_suffix('.zip.tmp')

    with zipfile.ZipFile(
        temp, 'w',
        zipfile.ZIP_DEFLATED,
        compresslevel=1
    ) as z:

        for p in sorted(DIR.rglob('*')):
            if (
                p.is_file()
                and 'checkpoints' not in p.parts
            ):
                z.write(
                    p,
                    p.relative_to(DIR.parent)
                )

    os.replace(temp, ZIP_FINAL)

# 9. Treinamento P08

if (
    (adaptador / 'adapter_model.safetensors').is_file()
    and metricas.is_file()
):
    anterior = json.loads(
        metricas.read_text(encoding='utf-8')
    )

    assert (
        anterior.get('treino_sha256') == sha(blob)
    ), 'Adaptador pertence a outro treino.'

    aviso(
        'P08 ja concluido: sem repetir o treinamento.'
    )

    if not ZIP_FINAL.is_file():
        zipar()

else:
    for nome in (
        'modelo',
        'modelo_base',
        'modelo_p05',
        'modelo_p06',
        'modelo_p07',
        'modelo_p08',
        'trainer'
    ):
        globals().pop(nome, None)

    gc.collect()
    torch.cuda.empty_cache()

    set_seed(SEED)

    aviso(
        'Carregando Llama 3 8B original '
        'em 4 bits na GPU 0...'
    )

    modelo = AutoModelForCausalLM.from_pretrained(
        BASE,
        token=TOKEN,
        device_map={'': 0},
        dtype=torch.float16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        ),
        low_cpu_mem_usage=True,
        attn_implementation='eager'
    )

    modelo.config.use_cache = False

    modelo = prepare_model_for_kbit_training(
        modelo,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            'use_reentrant': False
        }
    )

    modelo = get_peft_model(
        modelo,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias='none',
            task_type='CAUSAL_LM',
            target_modules=[
                'q_proj',
                'k_proj',
                'v_proj',
                'o_proj'
            ]
        )
    )

    aviso(
        'Llama + QLoRA carregados. '
        'Parametros treinaveis:',
        sum(
            p.numel()
            for p in modelo.parameters()
            if p.requires_grad
        )
    )

    class BackupPorEpoca(TrainerCallback):

        def on_save(
            self,
            args,
            state,
            control,
            **kwargs
        ):
            aviso(
                'Salvando adaptador apos epoca:',
                state.epoch
            )

            kwargs['model'].save_pretrained(
                str(adaptador),
                safe_serialization=True
            )

            tok.save_pretrained(
                str(adaptador)
            )

            zipar()

            aviso(
                'Backup disponivel:',
                ZIP_FINAL
            )

            return control

    ckpts = DIR / 'checkpoints'

    args = TrainingArguments(
        output_dir=str(ckpts),
        num_train_epochs=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-5,
        lr_scheduler_type='constant',
        warmup_steps=0,
        optim='paged_adamw_8bit',
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={
            'use_reentrant': False
        },
        save_strategy='epoch',
        save_total_limit=2,
        logging_steps=5,
        logging_first_step=True,
        report_to='none',
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        seed=SEED,
        data_seed=SEED
    )

    trainer = Trainer(
        model=modelo,
        args=args,
        train_dataset=dados,
        data_collator=colar,
        callbacks=[BackupPorEpoca()]
    )

    ultimo = (
        get_last_checkpoint(str(ckpts))
        if ckpts.is_dir()
        else None
    )

    aviso(
        'INICIANDO TREINAMENTO P08 —',
        len(dados),
        'instrucoes, 3 epocas.'
    )

    resultado = trainer.train(
        resume_from_checkpoint=ultimo
    )

    modelo.save_pretrained(
        str(adaptador),
        safe_serialization=True
    )

    tok.save_pretrained(
        str(adaptador)
    )

    met = {
        'piloto': 'P08',
        'treino_sha256': sha(blob),
        'epocas': 3,
        'passos': trainer.state.global_step,
        'loss_medio': float(
            resultado.training_loss
        ),
        'historico': trainer.state.log_history
    }

    metricas.write_text(
        json.dumps(
            met,
            ensure_ascii=False,
            indent=2
        ),
        encoding='utf-8'
    )

    zipar()

    aviso('TREINAMENTO P08 CONCLUIDO.')

    del trainer
    del modelo

    gc.collect()
    torch.cuda.empty_cache()

# 10. Resultado final

assert ZIP_FINAL.is_file()

aviso('ZIP FINAL:', ZIP_FINAL)

display(FileLink(str(ZIP_FINAL)))
