# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 27

# ================================================================
# PILOTO 06 — SWWC / Llama 3 8B Instruct / QLoRA
# Célula ÚNICA; usa somente arquivos do dataset conectado, sem variáveis anteriores.
# Preserva todos os arquivos dos Pilotos 04 e 05.
# NÃO executa avaliação final nem XGrammar nesta etapa.
# ================================================================

import os, gc, re, json, hashlib, zipfile
from pathlib import Path
from datetime import datetime, timezone

import torch
from torch.utils.data import Dataset
from kaggle_secrets import UserSecretsClient
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig,
    Trainer, TrainingArguments, set_seed
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# 1 — Configurações (mesmos hiperparâmetros do Piloto 05 concluído)
P06_FONTE = Path('/kaggle/input/datasets/gabrielgasg/llama3-piloto04-swpc-swwc')
P06_ARQUIVO = P06_FONTE / '02_treino_experimental_swpc_swwc.jsonl'
P06_BASE = 'meta-llama/Meta-Llama-3-8B-Instruct'
P06_PASTA = Path('/kaggle/working/Piloto_06_SWWC')
P06_ADAPTER = P06_PASTA / 'adapter_final'
P06_ZIP = Path('/kaggle/working/Piloto_06_SWWC.zip')
P06_SEMENTE = 42
P06_EPOCAS = 2
P06_LR = 1e-4
P06_ACUMULACAO = 4
P06_MAX_TOKENS = 512
P06_REFAZER = False

assert torch.cuda.is_available(), 'Ative GPU T4 em Settings > Accelerator.'
assert P06_ARQUIVO.is_file(), f'Arquivo não encontrado: {P06_ARQUIVO}'
P06_PASTA.mkdir(parents=True, exist_ok=True)

# Reaproveita apenas os DADOS do Piloto 04; não carrega seus adaptadores.
with P06_ARQUIVO.open(encoding='utf-8') as f:
    p06_originais = [json.loads(linha) for linha in f if linha.strip()]

p06_linguisticos = [x for x in p06_originais
                    if 'tipo' not in x['metadata']]
p06_swpc_originais = [x for x in p06_originais
                       if x['metadata'].get('tipo') == 'SWPC']
p06_swwc_originais = [x for x in p06_originais
                       if x['metadata'].get('tipo') == 'SWWC']

assert (len(p06_linguisticos), len(p06_swpc_originais),
        len(p06_swwc_originais)) == (30, 24, 30), (
    'Distribuição diferente da auditada: interrompendo por segurança.'
)
p06_ids_originais = [str(x['metadata']['item']) for x in p06_swwc_originais]
assert len(set(p06_ids_originais)) == 30, 'SWWC: itens duplicados no treino de origem.'

# Cinco itens presentes na base de treino também ocorrem no protocolo v0.1.
# O primeiro rastreio detectou B07 e B32; a segunda checagem encontrou
# mais 3 alvos nos itens de validade/decodificação (B25, B26, B29/B31).
# NÃO altera o dataset original do Piloto 04. Protocolo ainda é rascunho.
P06_EXCLUIDOS = {
    '看见': 'B07 (parse)',
    '吃饭': 'B32 (decodificacao)',
    '读书': 'B25 (validade/correcao)',
    '打破': 'B26 (validade/correcao)',
    '桌子': 'B29 (validade) / B31 (subestrutura de 小桌子)',
}
assert set(P06_EXCLUIDOS).issubset(set(p06_ids_originais)), (
    'Itens previstos para exclusao nao encontrados na base de treinamento: '
    + ', '.join(sorted(set(P06_EXCLUIDOS) - set(p06_ids_originais)))
)
p06_swwc = [x for x in p06_swwc_originais
            if str(x['metadata']['item']) not in P06_EXCLUIDOS]
assert len(p06_swwc) == 25, 'Esperados 25 itens SWWC após 5 exclusões.'
assert not ({str(x['metadata']['item']) for x in p06_swwc}
            & set(P06_EXCLUIDOS)), 'Vazamento persistente.'

# Checagem adicional de alvos lexicais explícitos no rascunho do professor.
# Não substitui a auditoria de famílias, 13 tokens e versão oficial congelada.
P06_ALVOS_PROTOCOLO_V01 = set('''跳舞 开门 黑板 冷水 买卖 美丽 看见 推倒 老虎 阿姨 石头 作者
高高兴兴 干干净净 看一看 走来走去 小桌子 老师们
蜜蜂 蜂蜜 牛奶 奶牛 人情 情人 到达 达到 带领 领带 上马 马上
读书 打破 大小 桌子
想一想 第三 园艺师 新房子'''.split())
p06_intersecao = ({str(x['metadata']['item']) for x in p06_swwc}
                  & P06_ALVOS_PROTOCOLO_V01)
assert not p06_intersecao, (
    'Novos possíveis vazamentos no protocolo v0.1: '
    + ', '.join(sorted(p06_intersecao))
)

# Também verifica a separação dos testes locais do Piloto 04.
p06_teste_antigo = P06_FONTE / '03_teste_estrutural_perguntas.jsonl'
assert p06_teste_antigo.is_file(), 'Teste estrutural histórico não localizado.'
with p06_teste_antigo.open(encoding='utf-8') as f:
    p06_testes_antigos = [json.loads(l) for l in f if l.strip()]
p06_itens_teste_antigos = {str(x['item']) for x in p06_testes_antigos
                           if x.get('tipo') == 'SWWC'}
assert not (p06_itens_teste_antigos & {str(x['metadata']['item']) for x in p06_swwc}), (
    'Sobreposição inesperada com os testes SWWC locais do Piloto 04.'
)

# 2 — Construção de 105 exemplos: 30 linguísticos + (25 x 3) SWWC
# Treino exclusivo da estrutura SWWC, sem qualquer dado estrutural SWPC.
def p06_exemplo(pergunta, resposta):
    return {'messages': [
        {'role': 'system', 'content': (
            'Responda em chinês simplificado. Se a pergunta exigir SWWC-BNF, '
            'preserve exatamente a sintaxe estrutural. Não use português.'
        )},
        {'role': 'user', 'content': pergunta},
        {'role': 'assistant', 'content': resposta}
    ]}

p06_registros = []
for x in p06_linguisticos:
    pergunta = next(m['content'] for m in x['messages'] if m['role'] == 'user')
    resposta = next(m['content'] for m in x['messages'] if m['role'] == 'assistant')
    p06_registros.append(p06_exemplo(pergunta, resposta))

for x in p06_swwc:
    item = str(x['metadata']['item'])
    resposta = next(m['content'] for m in x['messages'] if m['role'] == 'assistant')
    partes = re.split(r'\s*SWWC-BNF\s*[:：]\s*', resposta, maxsplit=1)
    assert len(partes) == 2, f'SWWC-BNF ausente no exemplo {item}'
    explicacao = partes[0].strip()
    codigo = partes[1].strip().rstrip('。').strip()
    assert explicacao and '<' in codigo and '>' in codigo, f'Código inválido: {item}'
    p06_registros.extend([
        p06_exemplo(
            f'Analise brevemente a palavra chinesa {item} e explique seu significado em chinês.',
            explicacao),
        p06_exemplo(
            f'Qual é a estrutura SWWC da palavra chinesa {item}? '
            'Responda em chinês e inclua o código SWWC-BNF.',
            resposta),
        p06_exemplo(
            f'Forneça a expressão SWWC-BNF da palavra chinesa {item}, '
            'seguindo as convenções de código estruturais; apresente apenas a expressão.',
            codigo)
    ])

assert len(p06_registros) == 105, f'Esperados 105, obtidos {len(p06_registros)}'
P06_TREINO = P06_PASTA / 'treino_105.jsonl'
with P06_TREINO.open('w', encoding='utf-8') as f:
    for x in p06_registros:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')

p06_sha_fonte = hashlib.sha256(P06_ARQUIVO.read_bytes()).hexdigest()
p06_sha_treino = hashlib.sha256(P06_TREINO.read_bytes()).hexdigest()
print('SWWC: 25 itens estruturais; 30 linguísticos; 105 instruções.')
print('Nenhum exemplo estrutural SWPC incluído.')
print('Excluídos para evitar vazamento:', ', '.join(f'{item} ({id_teste})' for item, id_teste in P06_EXCLUIDOS.items()))
print('SHA-256 do treino:', p06_sha_treino)

# 3 — Pular treino já concluído, com checagem dos dois arquivos essenciais
p06_concluido = ((P06_ADAPTER / 'adapter_config.json').is_file()
                  and (P06_ADAPTER / 'adapter_model.safetensors').is_file()
                  and (P06_PASTA / 'metricas.json').is_file())

if p06_concluido and not P06_REFAZER:
    print('Adaptador P06 já concluído e salvo: treino não repetido.')
else:
    # 4 — Carregar tokenizer e montar supervisão sem BatchEncoding + list
    p06_token = None
    try:
        p06_token = UserSecretsClient().get_secret('HF_TOKEN')
    except Exception:
        p06_token = os.environ.get('HF_TOKEN') or os.environ.get('HUGGING_FACE_HUB_TOKEN')
    assert p06_token, 'Adicione o segredo HF_TOKEN nas configurações do Kaggle.'
    # Disponibiliza autenticação ao PEFT ao salvar o adaptador, sem exibir token.
    os.environ['HF_TOKEN'] = p06_token
    os.environ['HUGGING_FACE_HUB_TOKEN'] = p06_token

    p06_tok = AutoTokenizer.from_pretrained(P06_BASE, token=p06_token, use_fast=True)
    if p06_tok.pad_token is None:
        p06_tok.pad_token = p06_tok.eos_token
    p06_tok.padding_side = 'right'
    assert '<|eot_id|>' in p06_tok.get_vocab(), 'Tokenizer sem o token de fim de turno do Llama 3.'
    p06_eot = p06_tok.convert_tokens_to_ids('<|eot_id|>')

    class P06Dataset(Dataset):
        def __init__(self, registros):
            self.itens = []
            maior = 0
            for i, registro in enumerate(registros):
                msgs = registro['messages']
                # Texto do chat → tokenizer(...)["input_ids"] é sempre lista.
                prompt = p06_tok.apply_chat_template(
                    msgs[:-1], tokenize=False, add_generation_prompt=True)
                prefixo_ids = p06_tok(prompt, add_special_tokens=False)['input_ids']
                resposta_ids = p06_tok(msgs[-1]['content'], add_special_tokens=False)['input_ids']
                assert resposta_ids, f'Resposta vazia no registro {i}'
                ids = prefixo_ids + resposta_ids + [p06_eot]
                labels = [-100] * len(prefixo_ids) + resposta_ids + [p06_eot]
                assert len(ids) == len(labels)
                maior = max(maior, len(ids))
                if len(ids) > P06_MAX_TOKENS:
                    raise ValueError(
                        f'Registro {i} possui {len(ids)} tokens (limite {P06_MAX_TOKENS}). '
                        'Treino cancelado sem truncamento.')
                self.itens.append({'input_ids': ids, 'attention_mask': [1]*len(ids), 'labels': labels})
            print(f'Dataset validado: {len(self.itens)} exemplos; máximo {maior} tokens.')
        def __len__(self):
            return len(self.itens)
        def __getitem__(self, i):
            return self.itens[i]

    class P06Collator:
        def __call__(self, batch):
            n = max(len(x['input_ids']) for x in batch)
            return {
                'input_ids': torch.tensor([
                    x['input_ids'] + [p06_tok.pad_token_id]*(n-len(x['input_ids']))
                    for x in batch], dtype=torch.long),
                'attention_mask': torch.tensor([
                    x['attention_mask'] + [0]*(n-len(x['attention_mask']))
                    for x in batch], dtype=torch.long),
                'labels': torch.tensor([
                    x['labels'] + [-100]*(n-len(x['labels']))
                    for x in batch], dtype=torch.long)
            }

    p06_dataset = P06Dataset(p06_registros)
    from transformers.utils import is_bitsandbytes_available
    assert is_bitsandbytes_available(), (
        'bitsandbytes não está disponível no Transformers. '
        'Repita a instalação e reinicie a sessão antes de executar.'
    )
    set_seed(P06_SEMENTE)

    # Limpar modelos de demonstrações anteriores, se ainda estiverem em memória.
    for nome in ('modelo_qlora', 'modelo', 'modelo_treino', 'treinador', 'trainer',
                 'modelos', 'base', 'modelo_base', 'p05_model', 'p05_trainer'):
        if nome in globals():
            del globals()[nome]
    gc.collect()
    torch.cuda.empty_cache()

    p06_qconf = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True
    )
    p06_model = AutoModelForCausalLM.from_pretrained(
        P06_BASE,
        token=p06_token,
        quantization_config=p06_qconf,
        device_map={'': 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation='eager'
    )
    p06_model.config.use_cache = False
    p06_model = prepare_model_for_kbit_training(
        p06_model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant': False}
    )
    p06_model = get_peft_model(p06_model, LoraConfig(
        r=8, lora_alpha=16, lora_dropout=0.05, bias='none',
        task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']
    ))
    p06_model.print_trainable_parameters()

    p06_args = TrainingArguments(
        output_dir=str(P06_PASTA / 'checkpoints'),
        num_train_epochs=P06_EPOCAS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=P06_ACUMULACAO,
        learning_rate=P06_LR,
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
        seed=P06_SEMENTE,
        data_seed=P06_SEMENTE
    )
    p06_trainer = Trainer(
        model=p06_model,
        args=p06_args,
        train_dataset=p06_dataset,
        data_collator=P06Collator()
    )
    print('Iniciando QLoRA do PILOTO 06: modelo original + SWWC.')
    p06_inicio = datetime.now(timezone.utc)
    # Se existe checkpoint DO PILOTO 06, retoma; caso contrário começa do zero.
    from transformers.trainer_utils import get_last_checkpoint
    p06_checkpoint = (get_last_checkpoint(str(P06_PASTA / 'checkpoints'))
                      if (P06_PASTA / 'checkpoints').exists() else None)
    if p06_checkpoint:
        raise RuntimeError(
            'Checkpoint parcial de uma execucao anterior detectado em ' + str(p06_checkpoint)
            + '. Nao retomar automaticamente com dataset possivelmente diferente.'
        )
    p06_resultado = p06_trainer.train()
    p06_fim = datetime.now(timezone.utc)

    P06_ADAPTER.mkdir(parents=True, exist_ok=True)
    p06_trainer.model.save_pretrained(str(P06_ADAPTER), safe_serialization=True)
    p06_tok.save_pretrained(str(P06_ADAPTER))
    p06_metricas = {
        'piloto': '06', 'estrutura': 'SWWC',
        'modelo_base': P06_BASE, 'base_inicial': 'original_sem_adaptador',
        'protocolo_referencia': 'XS-BNF v0.1 (rascunho; auditoria parcial)',
        'exemplos': len(p06_registros), 'itens_estruturais': len(p06_swwc),
        'exemplos_linguisticos': len(p06_linguisticos),
        'itens_excluidos_para_testes': P06_EXCLUIDOS,
        'itens_originais_swwc': len(p06_swwc_originais),
        'epocas': P06_EPOCAS, 'lr': P06_LR, 'acumulacao': P06_ACUMULACAO,
        'lora_r': 8, 'lora_alpha': 16, 'lora_dropout': 0.05,
        'max_tokens': P06_MAX_TOKENS, 'semente': P06_SEMENTE,
        'sha256_fonte': p06_sha_fonte, 'sha256_treino': p06_sha_treino,
        'sha256_teste_antigo': hashlib.sha256(p06_teste_antigo.read_bytes()).hexdigest(),
        'inicio_utc': p06_inicio.isoformat(), 'fim_utc': p06_fim.isoformat(),
        'train_loss': float(p06_resultado.training_loss),
        'passos': int(p06_trainer.state.global_step),
        'historico': p06_trainer.state.log_history
    }
    (P06_PASTA / 'metricas.json').write_text(
        json.dumps(p06_metricas, ensure_ascii=False, indent=2), encoding='utf-8')
    print('P06 CONCLUÍDO. Loss:', p06_metricas['train_loss'])
    print('Adapter:', P06_ADAPTER)
    del p06_trainer, p06_model, p06_dataset
    gc.collect()
    torch.cuda.empty_cache()

# 5 — Backup, sem checkpoints intermediários, para a pasta do Piloto 06.
assert (P06_ADAPTER / 'adapter_config.json').is_file(), 'Configuração do adaptador ausente.'
assert (P06_ADAPTER / 'adapter_model.safetensors').is_file(), 'Pesos do adaptador ausentes.'
with zipfile.ZipFile(P06_ZIP, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for arq in sorted(P06_ADAPTER.rglob('*')):
        if arq.is_file():
            z.write(arq, str(arq.relative_to(P06_PASTA.parent)))
    for arq in (P06_TREINO, P06_PASTA / 'metricas.json'):
        z.write(arq, str(arq.relative_to(P06_PASTA.parent)))
print('✅ PILOTO 06 SALVO:', P06_ZIP)
print('Tamanho ZIP:', round(P06_ZIP.stat().st_size / (1024**2), 2), 'MB')
print('O Piloto 05 está preservado; a avaliação XGrammar será feita depois.')
