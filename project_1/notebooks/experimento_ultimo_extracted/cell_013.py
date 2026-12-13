# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 13


import json
import time
import torch
from pathlib import Path
from tqdm.auto import tqdm

# Localizar automaticamente o arquivo de avaliação
arquivos = list(Path("/kaggle/input").rglob("piloto03_prompts.jsonl"))
assert len(arquivos) == 1, f"Arquivo não encontrado ou duplicado: {arquivos}"

with arquivos[0].open(encoding="utf-8") as f:
    perguntas = [json.loads(l) for l in f if l.strip()]

assert len(perguntas) == 30

# Arquivo de resultados
saida = Path("/kaggle/working/piloto03_baseline_llama3.jsonl")

# Permite continuar caso a execução seja interrompida
concluidas = set()
if saida.exists():
    with saida.open(encoding="utf-8") as f:
        for linha in f:
            if linha.strip():
                concluidas.add(json.loads(linha)["id"])

modelo.eval()

eos_ids = [tokenizer.eos_token_id]
eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
if isinstance(eot_id, int) and eot_id >= 0:
    eos_ids.append(eot_id)

print("Perguntas:", len(perguntas))
print("Já concluídas:", len(concluidas))
print("Iniciando avaliação...\n")

for item in tqdm(perguntas):
    if item["id"] in concluidas:
        continue

    inicio = time.time()

    entrada = tokenizer.apply_chat_template(
        item["messages"],
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to("cuda:0")

    with torch.inference_mode():
        resultado = modelo.generate(
            entrada,
            max_new_tokens=96,
            do_sample=False,
            eos_token_id=eos_ids,
            pad_token_id=tokenizer.eos_token_id
        )

    resposta = tokenizer.decode(
        resultado[0][entrada.shape[-1]:],
        skip_special_tokens=True
    ).strip()

    pergunta = next(
        m["content"] for m in item["messages"]
        if m["role"] == "user"
    )

    registro = {
        "id": item["id"],
        "categoria": item["categoria"],
        "pergunta": pergunta,
        "resposta_modelo": resposta,
        "modelo": MODELO,
        "experimento": "baseline_sem_finetuning",
        "quantizacao": "NF4_4bits",
        "max_new_tokens": 96,
        "do_sample": False,
        "tempo_segundos": round(time.time() - inicio, 2)
    }

    with saida.open("a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    print(f"\n{item['id']} | {pergunta}")
    print("Resposta:", resposta)

print("\n✅ AVALIAÇÃO FINALIZADA!")
print("Resultados salvos em:", saida)
