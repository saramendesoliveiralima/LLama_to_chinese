# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 18


import json
import csv
import random
import torch
from pathlib import Path

# === CONFIGURAÇÃO DO EXPERIMENTO ===

SEED = 42
EPOCAS = 2
TAXA_APRENDIZAGEM = 1e-4
ACUMULACAO = 4
MAX_TOKENS = 256

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

pasta_saida = Path("/kaggle/working/qlora_piloto02")
pasta_saida.mkdir(parents=True, exist_ok=True)

adaptador_final = pasta_saida / "adaptador_final"

if adaptador_final.exists():
    raise RuntimeError(
        "Já existe um adaptador final. "
        "Não execute o treinamento novamente."
    )

# === PREPARAR OS 30 EXEMPLOS ===

arquivo_treino = list(
    Path("/kaggle/input").rglob(
        "piloto02_rev1_pt_zh_treino.jsonl"
    )
)

assert len(arquivo_treino) == 1

with arquivo_treino[0].open(encoding="utf-8") as f:
    registros = [
        json.loads(linha)
        for linha in f if linha.strip()
    ]

assert len(registros) == 30

dados = []

for registro in registros:
    mensagens = registro["messages"]

    # Conversa completa, incluindo a resposta
    completo = tokenizer.apply_chat_template(
        mensagens,
        tokenize=True,
        add_generation_prompt=False
    )

    # Apenas sistema + usuário + início da resposta
    prefixo = tokenizer.apply_chat_template(
        mensagens[:-1],
        tokenize=True,
        add_generation_prompt=True
    )

    assert completo[:len(prefixo)] == prefixo
    assert len(completo) <= MAX_TOKENS
    assert len(completo) > len(prefixo)

    # Somente a resposta será utilizada no loss
    rotulos = (
        [-100] * len(prefixo)
        + completo[len(prefixo):]
    )

    dados.append({
        "input_ids": torch.tensor(
            [completo], dtype=torch.long
        ),
        "labels": torch.tensor(
            [rotulos], dtype=torch.long
        ),
        "attention_mask": torch.ones(
            (1, len(completo)), dtype=torch.long
        )
    })

print("Exemplos preparados:", len(dados))
print(
    "Maior sequência:",
    max(d["input_ids"].shape[1] for d in dados),
    "tokens"
)

# === OTIMIZADOR ===

modelo_qlora.config.use_cache = False
modelo_qlora.train()

otimizador = torch.optim.AdamW(
    [p for p in modelo_qlora.parameters()
     if p.requires_grad],
    lr=TAXA_APRENDIZAGEM
)

scaler = torch.amp.GradScaler("cuda")

historico = []

print("\n=== INICIANDO TREINAMENTO QLoRA ===")

for epoca in range(1, EPOCAS + 1):

    ordem = list(range(len(dados)))
    random.shuffle(ordem)

    perdas = []

    otimizador.zero_grad(set_to_none=True)

    for inicio in range(0, len(ordem), ACUMULACAO):

        grupo = ordem[inicio:inicio + ACUMULACAO]

        for indice in grupo:
            exemplo = {
                chave: valor.to("cuda:0")
                for chave, valor in dados[indice].items()
            }

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                resultado = modelo_qlora(**exemplo)
                perda = resultado.loss

            perdas.append(float(perda.detach()))

            scaler.scale(
                perda / len(grupo)
            ).backward()

        scaler.unscale_(otimizador)

        torch.nn.utils.clip_grad_norm_(
            modelo_qlora.parameters(), 1.0
        )

        scaler.step(otimizador)
        scaler.update()

        otimizador.zero_grad(set_to_none=True)

    perda_media = sum(perdas) / len(perdas)

    historico.append({
        "epoca": epoca,
        "loss_treinamento": perda_media,
        "exemplos": len(dados)
    })

    # Salvar o adaptador após cada época
    destino = pasta_saida / f"adaptador_epoca_{epoca}"
    modelo_qlora.save_pretrained(str(destino))

    # Salvar métricas
    with (pasta_saida / "historico_treino.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        escritor = csv.DictWriter(
            f, fieldnames=list(historico[0].keys())
        )
        escritor.writeheader()
        escritor.writerows(historico)

    print(
        f"Época {epoca}/{EPOCAS} | "
        f"Loss médio: {perda_media:.4f} | "
        f"Adaptador salvo"
    )

# === SALVAR RESULTADO FINAL ===

modelo_qlora.save_pretrained(str(adaptador_final))
tokenizer.save_pretrained(str(adaptador_final))

config_experimento = {
    "modelo_base": MODELO,
    "dataset": "piloto02_rev1_pt_zh_treino.jsonl",
    "exemplos": len(dados),
    "epocas": EPOCAS,
    "learning_rate": TAXA_APRENDIZAGEM,
    "gradient_accumulation": ACUMULACAO,
    "max_tokens": MAX_TOKENS,
    "seed": SEED,
    "quantizacao": "NF4 4 bits",
    "objetivo_loss": "somente_resposta_assistente"
}

with (pasta_saida / "config_experimento.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(
        config_experimento, f,
        ensure_ascii=False, indent=2
    )

modelo_qlora.eval()
modelo_qlora.config.use_cache = True

print("\n✅ TREINAMENTO CONCLUÍDO!")
print("Adaptador final:", adaptador_final)
print("Histórico:", pasta_saida / "historico_treino.csv")
