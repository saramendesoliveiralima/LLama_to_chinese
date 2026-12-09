# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 15


import json
import torch
from pathlib import Path
from tqdm.auto import tqdm

# Carregar as mesmas 30 perguntas
arquivo = list(
    Path("/kaggle/input").rglob("piloto03_prompts.jsonl")
)[0]

with arquivo.open(encoding="utf-8") as f:
    perguntas = [
        json.loads(linha)
        for linha in f if linha.strip()
    ]

# Novo arquivo: não substitui o baseline original
saida = Path(
    "/kaggle/working/piloto03_baseline_corrigido.jsonl"
)

concluidos = set()

if saida.exists():
    with saida.open(encoding="utf-8") as f:
        for linha in f:
            if linha.strip():
                concluidos.add(json.loads(linha)["id"])

eos_ids = [tokenizer.eos_token_id]
eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")

if eot_id is not None and eot_id >= 0:
    eos_ids.append(eot_id)

modelo.eval()

print("Perguntas:", len(perguntas))
print("Já concluídas:", len(concluidos))

for item in tqdm(perguntas):

    if item["id"] in concluidos:
        continue

    # Preparar conversa no formato do Llama 3
    prompt = tokenizer.apply_chat_template(
        item["messages"],
        tokenize=False,
        add_generation_prompt=True
    )

    entrada = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        return_attention_mask=True
    ).to("cuda:0")

    # Gerar resposta com máscara explícita
    with torch.inference_mode():
        resultado = modelo.generate(
            **entrada,
            max_new_tokens=96,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id
        )

    resposta = tokenizer.decode(
        resultado[0][entrada["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    registro = {
        "id": item["id"],
        "categoria": item["categoria"],
        "pergunta": item["messages"][-1]["content"],
        "resposta_modelo": resposta,
        "modelo": MODELO,
        "experimento": "baseline_corrigido",
        "quantizacao": "NF4_4bits",
        "max_new_tokens": 96,
        "do_sample": False
    }

    with saida.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(registro, ensure_ascii=False) + "\n"
        )

print("\n✅ BASELINE CORRIGIDO CONCLUÍDO!")
print("Arquivo:", saida)
