# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 56


# CÉLULA 2 — COMPARAR OS QUATRO MODELOS

PERGUNTA = "Como escrever em chinês a palavra vencer? E qual é a estrutura do caractere 胜?"

import json
import torch
from pathlib import Path
from datetime import datetime
from contextlib import nullcontext

assert "modelo_qlora" in globals(), (
    "Execute primeiro a célula 1."
)

modelos = [
    ("1. LLAMA ORIGINAL", None),
    ("2. PILOTO 02 — QLoRA", "default"),
    ("3. PILOTO 04 — CONTROLE", "p04_controle"),
    ("4. PILOTO 04 — SWPC/SWWC", "p04_swpc_swwc")
]

mensagens = [
    {
        "role": "system",
        "content": (
            "Responda exclusivamente em chinês simplificado, "
            "de forma breve, correta e natural. "
            "Não explique em português."
        )
    },
    {"role": "user", "content": PERGUNTA}
]

prompt = tokenizer.apply_chat_template(
    mensagens,
    tokenize=False,
    add_generation_prompt=True
)

entrada = tokenizer(
    prompt,
    return_tensors="pt",
    add_special_tokens=False,
    return_attention_mask=True
).to("cuda:0")

eos = [tokenizer.eos_token_id]
eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")

if isinstance(eot, int) and eot >= 0:
    eos.append(eot)

arquivo = Path(
    "/kaggle/working/demonstracao_quatro_modelos.jsonl"
)

print("\nPERGUNTA:", PERGUNTA, flush=True)

for titulo, adaptador in modelos:

    if adaptador is None:
        contexto = modelo_qlora.disable_adapter()
    else:
        modelo_qlora.set_adapter(adaptador)
        contexto = nullcontext()

    modelo_qlora.eval()

    with contexto, torch.inference_mode():
        resultado = modelo_qlora.generate(
            **entrada,
            max_new_tokens=64,
            do_sample=False,
            eos_token_id=eos,
            pad_token_id=tokenizer.eos_token_id
        )

    resposta = tokenizer.decode(
        resultado[0][entrada["input_ids"].shape[1]:],
        skip_special_tokens=True
    ).strip()

    print("\n" + titulo, flush=True)
    print(resposta, flush=True)

    with arquivo.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "data": datetime.now().isoformat(),
            "pergunta": PERGUNTA,
            "modelo": titulo,
            "resposta": resposta
        }, ensure_ascii=False) + "\n")

print("\n✅ COMPARAÇÃO CONCLUÍDA.")
