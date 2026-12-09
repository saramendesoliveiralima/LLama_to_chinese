# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 20


import json
import csv
import time
import torch
from pathlib import Path
from tqdm.auto import tqdm

# Arquivos de entrada e saída
arquivo_perguntas = list(
    Path("/kaggle/input").rglob("piloto03_prompts.jsonl")
)
assert len(arquivo_perguntas) == 1

with arquivo_perguntas[0].open(encoding="utf-8") as f:
    perguntas = [
        json.loads(linha) for linha in f if linha.strip()
    ]

assert len(perguntas) == 30

saida = Path("/kaggle/working/piloto03_pos_qlora.jsonl")

# Recuperar resultados já existentes, se houver
concluidos = set()

if saida.exists():
    with saida.open(encoding="utf-8") as f:
        for linha in f:
            if linha.strip():
                concluidos.add(json.loads(linha)["id"])

# Modelo treinado em modo de avaliação
modelo_qlora.eval()
modelo_qlora.config.use_cache = True

eos_ids = [tokenizer.eos_token_id]
eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")

if isinstance(eot_id, int) and eot_id >= 0:
    eos_ids.append(eot_id)

print("=== AVALIAÇÃO APÓS QLoRA ===")
print("Perguntas:", len(perguntas))
print("Já concluídas:", len(concluidos))

for item in tqdm(perguntas):
    if item["id"] in concluidos:
        continue

    inicio = time.time()

    # Mesma preparação do baseline corrigido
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

    with torch.inference_mode():
        resultado = modelo_qlora.generate(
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
        "modelo": "meta-llama/Meta-Llama-3-8B-Instruct",
        "experimento": "pos_qlora_piloto02",
        "quantizacao": "NF4_4bits",
        "epocas": 2,
        "max_new_tokens": 96,
        "do_sample": False,
        "tempo_segundos": round(
            time.time() - inicio, 2
        )
    }

    with saida.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(registro, ensure_ascii=False) + "\n"
        )

# Conferência final
with saida.open(encoding="utf-8") as f:
    respostas = [
        json.loads(linha) for linha in f if linha.strip()
    ]

ids = [r["id"] for r in respostas]

assert len(respostas) == 30
assert len(set(ids)) == 30

print("\n✅ AVALIAÇÃO DO MODELO TREINADO CONCLUÍDA!")
print("Respostas registradas:", len(respostas))
print("Arquivo:", saida)

# Comparação lado a lado com o baseline corrigido
baseline = Path(
    "/kaggle/working/piloto03_baseline_corrigido.jsonl"
)

if baseline.exists():
    with baseline.open(encoding="utf-8") as f:
        respostas_originais = {
            r["id"]: r
            for linha in f if linha.strip()
            for r in [json.loads(linha)]
        }

    comparacao = Path(
        "/kaggle/working/piloto03_comparacao.csv"
    )

    with comparacao.open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        escritor = csv.writer(f, delimiter=";")
        escritor.writerow([
            "ID", "Categoria", "Pergunta",
            "Llama original", "Llama QLoRA"
        ])

        for r in respostas:
            escritor.writerow([
                r["id"],
                r["categoria"],
                r["pergunta"],
                respostas_originais[r["id"]]["resposta_modelo"],
                r["resposta_modelo"]
            ])

    print("Comparação criada:", comparacao)
