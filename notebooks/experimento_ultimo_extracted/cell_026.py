# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 26

# ================================================================
# PILOTO 05 — SWPC / Llama 3 8B Instruct / QLoRA
# Célula ÚNICA e independente de variáveis das células anteriores.
# Mantém o Piloto 04 e o Piloto 06 intocados.
# NÃO executa avaliação final nem XGrammar nesta etapa.
# ================================================================

import os, gc, re, json, csv, hashlib, zipfile
from pathlib import Path
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

import torch
from torch.utils.data import Dataset
from kaggle_secrets import UserSecretsClient
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    Trainer, TrainingArguments, set_seed
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1 — Configurações (hiperparâmetros alinhados ao Piloto 04)
P05_FONTE = Path('/kaggle/input/datasets/gabrielgasg/llama3-piloto04-swpc-swwc')
P05_ARQUIVO = P05_FONTE / '02_treino_experimental_swpc_swwc.jsonl'
P05_BASE = 'meta-llama/Meta-Llama-3-8B-Instruct'
P05_PASTA = Path('/kaggle/working/Piloto_05_SWPC')
P05_ADAPTER = P05_PASTA / 'adapter_final'
P05_ZIP = Path('/kaggle/working/Piloto_05_SWPC.zip')
P05_SEMENTE = 42
P05_EPOCAS = 2
P05_LR = 1e-4
P05_ACUMULACAO = 4
P05_MAX_TOKENS = 512
P05_REFAZER = False

assert torch.cuda.is_available(), 'Ative GPU T4 em Settings > Accelerator.'
assert P05_ARQUIVO.is_file(), f'Arquivo não encontrado: {P05_ARQUIVO}'
P05_PASTA.mkdir(parents=True, exist_ok=True)

# Reaproveita apenas o ARQUIVO do Piloto 04; nunca usa seu adaptador.
with P05_ARQUIVO.open(encoding='utf-8') as f:
    p05_originais = [json.loads(linha) for linha in f if linha.strip()]

p05_linguisticos = [x for x in p05_originais
                    if 'tipo' not in x['metadata']]
p05_swpc = [x for x in p05_originais
            if x['metadata'].get('tipo') == 'SWPC']
p05_swwc = [x for x in p05_originais
            if x['metadata'].get('tipo') == 'SWWC']

assert (len(p05_linguisticos), len(p05_swpc), len(p05_swwc)) == (30, 24, 30), (
    'Distribuição diferente da auditada; pare para verificar os dados.'
)
p05_ids = [str(x['metadata']['item']) for x in p05_swpc]
assert len(set(p05_ids)) == 24, 'SWPC: itens duplicados no treinamento.'

# Conferência local preliminar com o protocolo v0.1, ainda em rascunho.
# NÃO substitui a auditoria completa nem os testes congelados do professor.
p05_alvos_v01 = set('呆 杏 旮 旯 含 吟 加 叻 犇 猋 骉 毳 皛 掱 朤 燚 叕 璪 缲 惙 啄 藻 森 㗊 畾 晶 垙 杳 部'.split())
p05_intersecao = set(p05_ids) & p05_alvos_v01
assert not p05_intersecao, (
    'Alvos em comum com o protocolo v0.1: ' + ', '.join(sorted(p05_intersecao))
)

# 2 — Construção dos 102 exemplos: 30 linguísticos + (24 x 3) SWPC
# Padrão fixado no delineamento discutido; sem qualquer dado SWWC.
def p05_exemplo(pergunta, resposta):
    return {'messages': [
        {'role': 'system', 'content': (
            'Responda em chinês simplificado. Se a pergunta exigir SWPC-BNF, '
            'preserve exatamente a sintaxe estrutural. Não use português.'
        )},
        {'role': 'user', 'content': pergunta},
        {'role': 'assistant', 'content': resposta}
    ]}

p05_registros = []
for x in p05_linguisticos:
    pergunta = next(m['content'] for m in x['messages'] if m['role'] == 'user')
    resposta = next(m['content'] for m in x['messages'] if m['role'] == 'assistant')
    p05_registros.append(p05_exemplo(pergunta, resposta))

for x in p05_swpc:
    item = str(x['metadata']['item'])
    resposta = next(m['content'] for m in x['messages'] if m['role'] == 'assistant')
    partes = re.split(r'\s*SWPC-BNF\s*[:：]\s*', resposta, maxsplit=1)
    assert len(partes) == 2, f'SWPC-BNF ausente no exemplo {item}'
    explicacao = partes[0].strip()
    codigo = partes[1].strip().rstrip('。').strip()
    assert explicacao and '<' in codigo and '>' in codigo, f'Código inválido: {item}'
    p05_registros.extend([
        p05_exemplo(
            f'Analise brevemente os componentes do caractere chinês {item}.',
            explicacao),
        p05_exemplo(
            f'Qual é a estrutura SWPC do caractere chinês {item}? '
            'Responda em chinês e inclua o código SWPC-BNF.',
            resposta),
        p05_exemplo(
            f'Forneça a expressão SWPC-BNF do caractere chinês {item}, '
            'seguindo as convenções de código estruturais; apresente apenas a expressão.',
            codigo)
    ])

assert len(p05_registros) == 102, f'Esperados 102, obtidos {len(p05_registros)}'
P05_TREINO = P05_PASTA / 'treino_102.jsonl'
with P05_TREINO.open('w', encoding='utf-8') as f:
    for x in p05_registros:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')

p05_sha_fonte = hashlib.sha256(P05_ARQUIVO.read_bytes()).hexdigest()
p05_sha_treino = hashlib.sha256(P05_TREINO.read_bytes()).hexdigest()
print('SWPC: 24 itens estruturais; 30 linguísticos; 102 instruções.')
print('Nenhum exemplo estrutural SWWC incluído.')
print('SHA-256 do treino:', p05_sha_treino)

# 3 — Pular treino já concluído, com checagem dos dois arquivos essenciais
p05_concluido = ((P05_ADAPTER / 'adapter_config.json').is_file()
                  and (P05_ADAPTER / 'adapter_model.safetensors').is_file()
                  and (P05_PASTA / 'metricas.json').is_file())

if p05_concluido and not P05_REFAZER:
    print('Adaptador P05 já concluído e salvo: treino não repetido.')
else:
    # 4 — Carregar tokenizer e montar supervisão sem BatchEncoding + list
    p05_token = None
    try:
        p05_token = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        p05_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    assert p05_token, 'Adicione o segredo HF_TOKEN nas configurações do Kaggle.'

    p05_tok = AutoTokenizer.from_pretrained(P05_BASE, token=p05_token, use_fast=True)
    if p05_tok.pad_token is None:
        p05_tok.pad_token = p05_tok.eos_token
    p05_tok.padding_side = 'right'
    assert '<|eot_id|>' in p05_tok.get_vocab(), 'Tokenizer sem o token de fim de turno do Llama 3.'
    p05_eot = p05_tok.convert_tokens_to_ids('<|eot_id|>')

    class P05Dataset(Dataset):
        def __init__(self, registros):
            self.itens = []
            maior = 0
            for i, registro in enumerate(registros):
                msgs = registro['messages']
                # Texto do chat → tokenizer(...)["input_ids"] é sempre lista.
                prompt = p05_tok.apply_chat_template(
                    msgs[:-1], tokenize=False, add_generation_prompt=True)
                prefixo_ids = p05_tok(prompt, add_special_tokens=False)['input_ids']
                resposta_ids = p05_tok(msgs[-1]['content'], add_special_tokens=False)['input_ids']
                assert resposta_ids, f'Resposta vazia no registro {i}'
                ids = prefixo_ids + resposta_ids + [p05_eot]
                labels = [-100] * len(prefixo_ids) + resposta_ids + [p05_eot]
                assert len(ids) == len(labels)
                maior = max(maior, len(ids))
                if len(ids) > P05_MAX_TOKENS:
                    raise ValueError(
                        f'Registro {i} possui {len(ids)} tokens (limite {P05_MAX_TOKENS}). '
                        'Treino cancelado sem truncamento.')
                self.itens.append({'input_ids': ids, 'attention_mask': [1]*len(ids), 'labels': labels})
            print(f'Dataset validado: {len(self.itens)} exemplos; máximo {maior} tokens.')
        def __len__(self):
            return len(self.itens)
        def __getitem__(self, i):
            return self.itens[i]

    class P05Collator:
        def __call__(self, batch):
            n = max(len(x['input_ids']) for x in batch)
            return {
                'input_ids': torch.tensor([
                    x['input_ids'] + [p05_tok.pad_token_id]*(n-len(x['input_ids']))
                    for x in batch], dtype=torch.long),
                'attention_mask': torch.tensor([
                    x['attention_mask'] + [0]*(n-len(x['attention_mask']))
                    for x in batch], dtype=torch.long),
                'labels': torch.tensor([
                    x['labels'] + [-100]*(n-len(x['labels']))
                    for x in batch], dtype=torch.long)
            }

    p05_dataset = P05Dataset(p05_registros)
    set_seed(P05_SEMENTE)

    # Limpar modelos de demonstrações anteriores, se ainda estiverem em memória.
    for nome in ('modelo_qlora', 'modelo', 'modelo_treino', 'treinador', 'trainer',
                 'modelos', 'base', 'modelo_base'):
        if nome in globals():
            del globals()[nome]
    gc.collect()
    torch.cuda.empty_cache()

    p05_qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    p05_model = AutoModelForCausalLM.from_pretrained(
        P05_BASE,
        token=p05_token,
        quantization_config=p05_qconf,
        device_map={'': 0},
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation='eager'
    )
    p05_model.config.use_cache = False
    p05_model = prepare_model_for_kbit_training(
        p05_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}
    )
    p05_model = get_peft_model(p05_model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias='none',
        task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']
    ))
    p05_model.print_trainable_parameters()

    p05_args = TrainingArguments(
        output_dir=str(P05_PASTA / 'checkpoints'),
        num_train_epochs=P05_EPOCAS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=P05_ACUMULACAO,
        learning_rate=P05_LR,
        lr_scheduler_type='constant',
        warmup_steps=0,
        optim='paged_adamw_8bit',
        fp16=True,
        bf16=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False},
        max_grad_norm=1.0,
        save_strategy='epoch',
        save_total_limit=2,
        logging_steps=5,
        logging_first_step=True,
        report_to='none',
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        seed=P05_SEMENTE,
        data_seed=P05_SEMENTE
    )
    p05_trainer = Trainer(
        model=p05_model,
        args=p05_args,
        train_dataset=p05_dataset,
        data_collator=P05Collator()
    )
    print('Iniciando QLoRA do PILOTO 05: modelo original + SWPC.')
    p05_inicio = datetime.now(timezone.utc)
    # Se já existe um checkpoint intermediário, retoma; caso contrário começa do zero.
    from transformers.trainer_utils import get_last_checkpoint
    p05_checkpoint = (get_last_checkpoint(str(P05_PASTA / 'checkpoints'))
                      if (P05_PASTA / 'checkpoints').exists() else None)
    p05_resultado = p05_trainer.train(resume_from_checkpoint=p05_checkpoint)
    p05_fim = datetime.now(timezone.utc)

    P05_ADAPTER.mkdir(parents=True, exist_ok=True)
    p05_trainer.model.save_pretrained(str(P05_ADAPTER), safe_serialization=True)
    p05_tok.save_pretrained(str(P05_ADAPTER))
    p05_metricas = {
        'piloto': '05', 'estrutura': 'SWPC',
        'modelo_base': P05_BASE, 'base_inicial': 'original_sem_adaptador',
        'protocolo_referencia': 'XS-BNF v0.1 (rascunho; auditoria parcial)',
        'exemplos': len(p05_registros), 'itens_estruturais': len(p05_swpc),
        'exemplos_linguisticos': len(p05_linguisticos),
        'epocas': P05_EPOCAS, 'lr': P05_LR, 'acumulacao': P05_ACUMULACAO,
        'lora_r': 8, 'lora_alpha': 16, 'lora_dropout': 0.05,
        'max_tokens': P05_MAX_TOKENS, 'semente': P05_SEMENTE,
        'sha256_fonte': p05_sha_fonte, 'sha256_treino': p05_sha_treino,
        'inicio_utc': p05_inicio.isoformat(), 'fim_utc': p05_fim.isoformat(),
        'train_loss': float(p05_resultado.training_loss),
        'passos': int(p05_trainer.state.global_step),
        'historico': p05_trainer.state.log_history
    }
    (P05_PASTA / 'metricas.json').write_text(
        json.dumps(p05_metricas, ensure_ascii=False, indent=2), encoding='utf-8')
    print('P05 CONCLUÍDO. Loss:', p05_metricas['train_loss'])
    print('Adapter:', P05_ADAPTER)
    del p05_trainer, p05_model, p05_dataset
    gc.collect()
    torch.cuda.empty_cache()

# 5 — Backup, sem checkpoints intermediários, para o projeto geral.
assert (P05_ADAPTER / 'adapter_config.json').is_file(), 'Configuração do adaptador ausente.'
assert (P05_ADAPTER / 'adapter_model.safetensors').is_file(), 'Pesos do adaptador ausentes.'
with zipfile.ZipFile(P05_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for arq in sorted(P05_ADAPTER.rglob('*')):
        if arq.is_file():
            z.write(arq, str(arq.relative_to(P05_PASTA.parent)))
    for arq in (P05_TREINO, P05_PASTA / 'metricas.json'):
        z.write(arq, str(arq.relative_to(P05_PASTA.parent)))
print('✅ PILOTO 05 SALVO:', P05_ZIP)
print('Tamanho ZIP:', round(P05_ZIP.stat().st_size / (1024**2), 2), 'MB')
print('O Piloto 06 e a avaliação com XGrammar serão realizados separadamente.')
