# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 29

tokenizer = AutoTokenizer.from_pretrained(BASE, token=TOKEN, use_fast=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'left'
eot_id = tokenizer.convert_tokens_to_ids('<|eot_id|>')
eos_ids = [tokenizer.eos_token_id]
if isinstance(eot_id, int) and eot_id >= 0 and eot_id not in eos_ids:
    eos_ids.append(eot_id)

quantizacao = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type='nf4',
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True
)
modelo_base = AutoModelForCausalLM.from_pretrained(
    BASE, token=TOKEN, quantization_config=quantizacao,
    device_map={'': 0}, dtype=torch.float16,
    low_cpu_mem_usage=True, attn_implementation='eager'
)
modelo_base.eval()

def inferir(modelo, nome):
    arquivo = SAIDA / f'{nome}.jsonl'
    existentes = jsonl(arquivo) if arquivo.exists() else []
    assert all(x.get('assinatura') == ASSINATURA for x in existentes), (
        f'Resultados antigos incompatíveis em {arquivo}.'
    )
    concluidos = {str(x['id']) for x in existentes}
    assert len(concluidos) == len(existentes), 'Há registros duplicados.'
    print(f'\n{nome}: {len(concluidos)}/{len(items)} já concluídos')

    for item in tqdm(items, desc=nome):
        if str(item['id']) in concluidos:
            continue
        pergunta = next(
            (m['content'] for m in reversed(item['messages']) if m['role'] == 'user'),
            None
        )
        assert pergunta, f"Falta pergunta no teste {item['id']}"
        mensagens = [
            {'role': 'system', 'content': SISTEMA},
            {'role': 'user', 'content': pergunta}
        ]
        prompt = tokenizer.apply_chat_template(
            mensagens, tokenize=False, add_generation_prompt=True
        )
        entradas = tokenizer(
            prompt, add_special_tokens=False, return_tensors='pt',
            return_attention_mask=True
        ).to('cuda:0')
        with torch.inference_mode():
            resposta_ids = modelo.generate(
                **entradas, do_sample=False, num_beams=1,
                max_new_tokens=MAX_NOVOS_TOKENS,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.eos_token_id
            )[0, entradas['input_ids'].shape[1]:]
        resposta = tokenizer.decode(resposta_ids, skip_special_tokens=True).strip()
        n_gerados = int(resposta_ids.numel())
        ultimo_id = int(resposta_ids[-1]) if n_gerados else None
        registro = {
            'assinatura': ASSINATURA,
            'id': str(item['id']), 'tipo': 'SWPC',
            'item': str(item.get('item', '')),
            'pergunta': pergunta,
            'modelo': nome,
            'resposta_bruta': resposta,
            'n_tokens_gerados': n_gerados,
            'limite_atingido': (
                n_gerados >= MAX_NOVOS_TOKENS and ultimo_id not in eos_ids
            ),
            'timestamp_utc': datetime.now(timezone.utc).isoformat()
        }
        with arquivo.open('a', encoding='utf-8') as f:
            f.write(json.dumps(registro, ensure_ascii=False) + '\n')
    return {x['id']: x for x in jsonl(arquivo)}

# Baseline primeiro, SEM PEFT.
assert not isinstance(modelo_base, PeftModel), 'Baseline não está limpo!'
original = inferir(modelo_base, 'llama_original_swpc')

# Em seguida, PEFT é aplicado ao MESMO modelo-base, sem retreinamento.
modelo_p05 = PeftModel.from_pretrained(
    modelo_base, str(ADAPTADOR), is_trainable=False
)
modelo_p05.eval()
treinado = inferir(modelo_p05, 'llama_p05_swpc')

# Comparação apenas descritiva até obter gabaritos congelados.
comparacao = SAIDA / 'comparacao_bruta.csv'
with comparacao.open('w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f, delimiter=';')
    writer.writerow(['id', 'item', 'pergunta', 'llama_original', 'llama_p05'])
    for item in items:
        i = str(item['id'])
        writer.writerow([
            i, item.get('item', ''), original[i]['pergunta'],
            original[i]['resposta_bruta'], treinado[i]['resposta_bruta']
        ])

print('\n=== AVALIAÇÃO EXPLORATÓRIA CONCLUÍDA ===')
print('Comparações:', len(items))
for item in items[:3]:
    k = str(item['id'])
    print('\n', k, '|', item.get('item', ''))
    print('Original:', original[k]['resposta_bruta'][:300])
    print('P05:     ', treinado[k]['resposta_bruta'][:300])
print('\nNão há nota de acerto sem gabaritos oficiais verificados.')

with zipfile.ZipFile(ZIP_FINAL, 'w', zipfile.ZIP_DEFLATED) as z:
    for arquivo in sorted(SAIDA.glob('*')):
        if arquivo.is_file():
            z.write(arquivo, arcname=f'{SAIDA.name}/{arquivo.name}')
print('ZIP:', ZIP_FINAL)
print('Tamanho:', round(ZIP_FINAL.stat().st_size / 1024**2, 2), 'MB')
display(FileLink(str(ZIP_FINAL)))

del modelo_p05, modelo_base
gc.collect()
torch.cuda.empty_cache()
