# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 23


# ==========================================================
# PILOTO 04 — EXPERIMENTO COMPLETO SWPC / SWWC
# Llama 3 8B Instruct | QLoRA | Grupos A e B
# ==========================================================

import json
import csv
import random
import hashlib
import shutil
import torch

from pathlib import Path
from datetime import datetime, timezone
from contextlib import nullcontext
from collections import defaultdict
from zipfile import ZipFile, ZIP_DEFLATED
from peft import LoraConfig
from tqdm.auto import tqdm

# -------------------------------
# 1. CONFIGURAÇÃO
# -------------------------------

SEED = 42
EPOCAS = 2
LR = 1e-4
ACUMULACAO = 4
MAX_TOKENS_TREINO = 512
MAX_TOKENS_RESPOSTA = 96

PASTA_DADOS = Path(
    "/kaggle/input/datasets/gabrielgasg/"
    "llama3-piloto04-swpc-swwc"
)

SAIDA = Path("/kaggle/working/piloto04_resultados")
ZIP_FINAL = Path(
    "/kaggle/working/Piloto04_Resultados_Completos.zip"
)

ADAPTADORES = {
    "controle": "p04_controle",
    "experimental": "p04_swpc_swwc"
}

assert torch.cuda.is_available(), "GPU indisponível."
assert "modelo_qlora" in globals(), (
    "O Llama não está carregado nesta sessão."
)
assert "tokenizer" in globals(), "Tokenizer não encontrado."

# Impedir treinamento duplicado sobre adaptadores existentes
for nome in ADAPTADORES.values():
    assert nome not in modelo_qlora.peft_config, (
        f"Adaptador {nome} já existe. "
        "Não execute novamente este experimento."
    )

assert not ZIP_FINAL.exists(), (
    "O ZIP final já existe. Não execute novamente."
)

SAIDA.mkdir(parents=True, exist_ok=True)

print("=== PILOTO 04 — INÍCIO ===", flush=True)
print("GPU:", torch.cuda.get_device_name(0), flush=True)
print("Modelo: Llama 3 8B Instruct", flush=True)

# -------------------------------
# 2. CARREGAR DADOS
# -------------------------------

def ler_jsonl(caminho):
    with caminho.open(encoding="utf-8") as f:
        return [
            json.loads(linha)
            for linha in f if linha.strip()
        ]

caminho_controle = (
    PASTA_DADOS / "01_treino_controle.jsonl"
)
caminho_experimental = (
    PASTA_DADOS / "02_treino_experimental_swpc_swwc.jsonl"
)
caminho_estrutural = (
    PASTA_DADOS / "03_teste_estrutural_perguntas.jsonl"
)

controle = ler_jsonl(caminho_controle)
experimental = ler_jsonl(caminho_experimental)
teste_estrutural = ler_jsonl(caminho_estrutural)

caminhos_ling = list(
    Path("/kaggle/input").rglob("piloto03_prompts.jsonl")
)
assert len(caminhos_ling) == 1
teste_linguistico = ler_jsonl(caminhos_ling[0])

assert (
    len(controle) == 84
    and len(experimental) == 84
    and len(teste_estrutural) == 30
    and len(teste_linguistico) == 30
)

assert all(
    a["messages"][:-1] == b["messages"][:-1]
    for a, b in zip(controle, experimental)
)

print("Controle:", len(controle))
print("Experimental:", len(experimental))
print("Teste estrutural:", len(teste_estrutural))
print("Teste linguístico:", len(teste_linguistico))

# -------------------------------
# 3. PREPARAR TREINAMENTO
# -------------------------------

def preparar_treino(registros):
    preparados = []

    for registro in registros:
        mensagens = registro["messages"]

        completo = tokenizer.apply_chat_template(
            mensagens,
            tokenize=True,
            add_generation_prompt=False
        )

        prefixo = tokenizer.apply_chat_template(
            mensagens[:-1],
            tokenize=True,
            add_generation_prompt=True
        )

        assert completo[:len(prefixo)] == prefixo
        assert len(completo) <= MAX_TOKENS_TREINO, (
            "Exemplo ultrapassou o limite de tokens."
        )

        labels = (
            [-100] * len(prefixo)
            + completo[len(prefixo):]
        )

        preparados.append({
            "input_ids": torch.tensor(
                [completo], dtype=torch.long
            ),
            "attention_mask": torch.ones(
                (1, len(completo)), dtype=torch.long
            ),
            "labels": torch.tensor(
                [labels], dtype=torch.long
            )
        })

    return preparados

dados_A = preparar_treino(controle)
dados_B = preparar_treino(experimental)

print("\nDados de treinamento preparados.", flush=True)

# -------------------------------
# 4. FUNÇÃO DE AVALIAÇÃO
# -------------------------------

eos_ids = [tokenizer.eos_token_id]

eot = tokenizer.convert_tokens_to_ids("<|eot_id|>")
if isinstance(eot, int) and eot >= 0:
    eos_ids.append(eot)

eos_ids = list(set(eos_ids))

resultados = defaultdict(dict)

def avaliar(grupo, tipo, perguntas):

    print(
        f"\nAvaliando {grupo} — {tipo}",
        flush=True
    )

    arquivo_saida = SAIDA / f"{grupo}_{tipo}.jsonl"
    respostas = []

    modelo_qlora.eval()
    modelo_qlora.config.use_cache = True

    if grupo == "original":
        contexto = modelo_qlora.disable_adapter()
    else:
        modelo_qlora.set_adapter(
            ADAPTADORES[grupo]
        )
        contexto = nullcontext()

    with contexto:

        for item in tqdm(perguntas):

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
                gerado = modelo_qlora.generate(
                    **entrada,
                    max_new_tokens=MAX_TOKENS_RESPOSTA,
                    do_sample=False,
                    eos_token_id=eos_ids,
                    pad_token_id=tokenizer.eos_token_id
                )

            resposta = tokenizer.decode(
                gerado[0][entrada["input_ids"].shape[1]:],
                skip_special_tokens=True
            ).strip()

            registro = {
                "id": item["id"],
                "categoria": item.get(
                    "tipo",
                    item.get("categoria", "")
                ),
                "item": item.get("item", ""),
                "pergunta": item["messages"][-1]["content"],
                "resposta_modelo": resposta,
                "grupo": grupo,
                "teste": tipo
            }

            respostas.append(registro)

            # Salvar cada resposta imediatamente
            with arquivo_saida.open(
                "a", encoding="utf-8"
            ) as f:
                f.write(
                    json.dumps(
                        registro, ensure_ascii=False
                    ) + "\n"
                )

    assert len(respostas) == 30
    resultados[tipo][grupo] = respostas

    print(
        f"✅ {grupo} — {tipo}: 30 respostas salvas",
        flush=True
    )

# -------------------------------
# 5. BASELINE ORIGINAL
# -------------------------------

print("\n=== ETAPA 1: LLAMA ORIGINAL ===", flush=True)

avaliar(
    "original",
    "estrutural",
    teste_estrutural
)

# Reutilizar baseline linguístico anterior, se válido
baseline_antigo = Path(
    "/kaggle/working/piloto03_baseline_corrigido.jsonl"
)

reutilizado = False

if baseline_antigo.exists():

    registros_antigos = ler_jsonl(baseline_antigo)

    ids_esperados = {
        item["id"] for item in teste_linguistico
    }

    if (
        len(registros_antigos) == 30
        and {r["id"] for r in registros_antigos}
        == ids_esperados
    ):
        normalizados = []

        for r in registros_antigos:
            normalizados.append({
                "id": r["id"],
                "categoria": r["categoria"],
                "item": "",
                "pergunta": r["pergunta"],
                "resposta_modelo": r["resposta_modelo"],
                "grupo": "original",
                "teste": "linguistico"
            })

        resultados["linguistico"]["original"] = (
            normalizados
        )

        with (
            SAIDA / "original_linguistico.jsonl"
        ).open("w", encoding="utf-8") as f:

            for r in normalizados:
                f.write(
                    json.dumps(r, ensure_ascii=False)
                    + "\n"
                )

        reutilizado = True
        print(
            "✅ Baseline linguístico anterior reutilizado.",
            flush=True
        )

if not reutilizado:
    avaliar(
        "original",
        "linguistico",
        teste_linguistico
    )

# -------------------------------
# 6. CONFIGURAÇÃO QLoRA
# -------------------------------

CONFIG_LORA = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj"
    ],
    bias="none",
    task_type="CAUSAL_LM"
)

historico = []

def salvar_historico():

    destino = SAIDA / "historico_treinamento.csv"

    with destino.open(
        "w", encoding="utf-8", newline=""
    ) as f:

        escritor = csv.DictWriter(
            f,
            fieldnames=[
                "grupo", "epoca",
                "loss_medio", "exemplos"
            ]
        )

        escritor.writeheader()
        escritor.writerows(historico)

# -------------------------------
# 7. TREINAMENTO DOS DOIS GRUPOS
# -------------------------------

def treinar(grupo, dados):

    nome = ADAPTADORES[grupo]

    print(
        f"\n=== TREINANDO {grupo.upper()} ===",
        flush=True
    )

    # Mesma inicialização aleatória dos adaptadores
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    # Novo adaptador; não continua o Piloto 02
    modelo_qlora.add_adapter(
        nome,
        CONFIG_LORA
    )

    modelo_qlora.set_adapter(nome)

    # Garantir que somente este adaptador é treinado
    treinaveis = [
        n for n, p in modelo_qlora.named_parameters()
        if p.requires_grad
    ]

    assert treinaveis
    assert all(
        f".{nome}." in n for n in treinaveis
    ), "Parâmetros indevidos estão treináveis!"

    print(
        "Parâmetros treináveis:",
        sum(
            p.numel()
            for p in modelo_qlora.parameters()
            if p.requires_grad
        ),
        flush=True
    )

    modelo_qlora.config.use_cache = False
    modelo_qlora.train()

    otimizador = torch.optim.AdamW(
        [
            p for p in modelo_qlora.parameters()
            if p.requires_grad
        ],
        lr=LR
    )

    scaler = torch.amp.GradScaler("cuda")

    for epoca in range(1, EPOCAS + 1):

        ordem = list(range(len(dados)))

        random.Random(
            SEED + epoca
        ).shuffle(ordem)

        perdas = []

        otimizador.zero_grad(set_to_none=True)

        for inicio in range(
            0, len(ordem), ACUMULACAO
        ):

            grupo_indices = ordem[
                inicio:inicio + ACUMULACAO
            ]

            for indice in grupo_indices:

                exemplo = {
                    k: v.to("cuda:0")
                    for k, v in dados[indice].items()
                }

                with torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16
                ):

                    saida_modelo = modelo_qlora(
                        **exemplo
                    )

                    loss = saida_modelo.loss

                if not torch.isfinite(loss).item():
                    raise RuntimeError(
                        "Loss não finito no treinamento."
                    )

                perdas.append(
                    float(loss.detach().item())
                )

                scaler.scale(
                    loss / len(grupo_indices)
                ).backward()

            scaler.unscale_(otimizador)

            torch.nn.utils.clip_grad_norm_(
                modelo_qlora.parameters(),
                1.0
            )

            scaler.step(otimizador)
            scaler.update()

            otimizador.zero_grad(
                set_to_none=True
            )

        loss_medio = sum(perdas) / len(perdas)

        historico.append({
            "grupo": grupo,
            "epoca": epoca,
            "loss_medio": round(loss_medio, 6),
            "exemplos": len(dados)
        })

        salvar_historico()

        # Salvar após cada época
        destino = (
            SAIDA / "adaptadores" / nome
        )

        modelo_qlora.save_pretrained(
            str(destino),
            selected_adapters=[nome]
        )

        print(
            f"✅ {grupo} — época {epoca}/{EPOCAS}"
            f" | loss: {loss_medio:.4f}",
            flush=True
        )

    modelo_qlora.eval()
    modelo_qlora.config.use_cache = True

    del otimizador, scaler
    torch.cuda.empty_cache()

# -------------------------------
# 8. GRUPO A — CONTROLE
# -------------------------------

treinar("controle", dados_A)

avaliar(
    "controle",
    "estrutural",
    teste_estrutural
)

avaliar(
    "controle",
    "linguistico",
    teste_linguistico
)

# -------------------------------
# 9. GRUPO B — SWPC / SWWC
# -------------------------------

treinar("experimental", dados_B)

avaliar(
    "experimental",
    "estrutural",
    teste_estrutural
)

avaliar(
    "experimental",
    "linguistico",
    teste_linguistico
)

# -------------------------------
# 10. GERAR COMPARAÇÕES
# -------------------------------

def gerar_comparacao(tipo):

    listas = resultados[tipo]

    indices = {
        grupo: {
            r["id"]: r
            for r in listas[grupo]
        }
        for grupo in [
            "original",
            "controle",
            "experimental"
        ]
    }

    destino = SAIDA / f"comparacao_{tipo}.csv"

    with destino.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        escritor = csv.writer(f, delimiter=";")

        escritor.writerow([
            "ID",
            "Categoria",
            "Pergunta",
            "Llama original",
            "Grupo A Controle",
            "Grupo B SWPC SWWC"
        ])

        for item in (
            teste_estrutural
            if tipo == "estrutural"
            else teste_linguistico
        ):

            id_ = item["id"]

            escritor.writerow([
                id_,
                item.get(
                    "tipo",
                    item.get("categoria", "")
                ),
                item["messages"][-1]["content"],
                indices["original"][id_]["resposta_modelo"],
                indices["controle"][id_]["resposta_modelo"],
                indices["experimental"][id_]["resposta_modelo"]
            ])

    print("✅ Comparação:", destino.name)

gerar_comparacao("estrutural")
gerar_comparacao("linguistico")

# -------------------------------
# 11. MÉTRICA SIMPLES DE ESCRITA
# -------------------------------

def somente_hanzi_sem_latim(texto):

    tem_chines = any(
        "\u3400" <= c <= "\u9fff"
        for c in texto
    )

    tem_latim = any(
        ("A" <= c <= "Z")
        or ("a" <= c <= "z")
        for c in texto
    )

    return tem_chines and not tem_latim

resumo = []

for tipo in ["estrutural", "linguistico"]:

    for grupo in [
        "original",
        "controle",
        "experimental"
    ]:

        registros = resultados[tipo][grupo]

        quantidade = sum(
            somente_hanzi_sem_latim(
                r["resposta_modelo"]
            )
            for r in registros
        )

        resumo.append({
            "teste": tipo,
            "grupo": grupo,
            "respostas": len(registros),
            "hanzi_sem_latim": quantidade
        })

with (SAIDA / "metricas_formato.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:

    escritor = csv.DictWriter(
        f,
        fieldnames=list(resumo[0].keys()),
        delimiter=";"
    )

    escritor.writeheader()
    escritor.writerows(resumo)

# -------------------------------
# 12. METODOLOGIA E PROVENIÊNCIA
# -------------------------------

def sha256(caminho):
    return hashlib.sha256(
        caminho.read_bytes()
    ).hexdigest()

config = {
    "experimento": "Piloto 04 SWPC/SWWC",
    "data_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "modelo_base": (
        "meta-llama/Meta-Llama-3-8B-Instruct"
    ),
    "quantizacao": "NF4 4 bits",
    "treino_controle": 84,
    "treino_experimental": 84,
    "teste_estrutural": 30,
    "teste_linguistico": 30,
    "epocas": EPOCAS,
    "learning_rate": LR,
    "acumulacao_gradientes": ACUMULACAO,
    "seed": SEED,
    "loss": "somente_respostas_assistente",
    "modelo_original": (
        "pesos-base com adaptadores desativados"
    ),
    "grupos_independentes": True,
    "sha256_controle": sha256(caminho_controle),
    "sha256_experimental": sha256(
        caminho_experimental
    ),
    "sha256_teste_estrutural": sha256(
        caminho_estrutural
    )
}

with (SAIDA / "metodologia.json").open(
    "w", encoding="utf-8"
) as f:

    json.dump(
        config,
        f,
        indent=2,
        ensure_ascii=False
    )

# -------------------------------
# 13. BACKUP COMPLETO
# -------------------------------

with ZipFile(
    ZIP_FINAL,
    "w",
    ZIP_DEFLATED
) as zipf:

    for arquivo in SAIDA.rglob("*"):

        if arquivo.is_file():
            zipf.write(
                arquivo,
                arquivo.relative_to(SAIDA.parent)
            )

(SAIDA / "CONCLUIDO.txt").write_text(
    "Piloto 04 concluído com sucesso.",
    encoding="utf-8"
)

# -------------------------------
# 14. RESULTADO FINAL
# -------------------------------

print("\n" + "=" * 50)
print("✅ PILOTO 04 CONCLUÍDO!")
print("=" * 50)

print("\nHISTÓRICO DE TREINAMENTO")

for r in historico:
    print(
        f"{r['grupo']} | "
        f"época {r['epoca']} | "
        f"loss {r['loss_medio']:.4f}"
    )

print("\nMÉTRICAS DE FORMATO")

for r in resumo:
    print(
        f"{r['teste']} | "
        f"{r['grupo']} | "
        f"{r['hanzi_sem_latim']}/30"
    )

print("\nRESULTADOS:")
print("Pasta:", SAIDA)
print("ZIP:", ZIP_FINAL)
print(
    "Tamanho ZIP:",
    round(
        ZIP_FINAL.stat().st_size / 1024**2,
        2
    ),
    "MB"
)

print("\n✅ EXPERIMENTO FINALIZADO.")
