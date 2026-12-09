# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 55


# =====================================================
# CÉLULA 1 — CARREGAMENTO DOS QUATRO MODELOS
# Llama original + Piloto 02 + Controle + SWPC/SWWC
# NÃO REALIZA TREINAMENTO
# =====================================================

import sys
import subprocess
import importlib
import importlib.metadata as md
import zipfile
from pathlib import Path

# 1. CORRIGIR BITSANDBYTES, SE NECESSÁRIO

try:
    versao_bnb = md.version("bitsandbytes")
except md.PackageNotFoundError:
    versao_bnb = None

if versao_bnb != "0.49.0":
    print("Configurando bitsandbytes...", flush=True)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "--no-deps", "bitsandbytes==0.49.0"
    ])

# Limpar referências antigas das bibliotecas
# após as atualizações realizadas nesta sessão

if "modelo_qlora" not in globals():

    for nome in list(sys.modules):
        if nome.split(".")[0] in {
            "bitsandbytes",
            "transformers",
            "huggingface_hub",
            "peft"
        }:
            sys.modules.pop(nome, None)

    importlib.invalidate_caches()

# 2. IMPORTAR BIBLIOTECAS

import torch
from kaggle_secrets import UserSecretsClient

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

from peft import PeftModel

assert torch.cuda.is_available(), (
    "GPU indisponível. Ative a Tesla T4 no Kaggle."
)

print("CUDA disponível:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("BitsAndBytes:", md.version("bitsandbytes"))

# 3. LOCALIZAR OS BACKUPS

destino = Path("/kaggle/working/modelos_restaurados")
destino.mkdir(parents=True, exist_ok=True)

raizes = [
    Path("/kaggle/input"),
    Path("/kaggle/working")
]

backups = [
    "Llama3_QLoRA_Piloto02.zip",
    "Piloto04_Resultados_Completos.zip"
]

for nome in backups:

    encontrados = [
        arquivo
        for raiz in raizes
        for arquivo in raiz.rglob(nome)
        if arquivo.is_file()
    ]

    if encontrados:

        pasta_extraida = destino / Path(nome).stem

        if not pasta_extraida.exists():
            pasta_extraida.mkdir(parents=True)

            print("Extraindo:", nome, flush=True)

            with zipfile.ZipFile(encontrados[0]) as zipf:
                zipf.extractall(pasta_extraida)

# 4. ENCONTRAR OS ADAPTADORES

def encontrar_adaptador(nome):

    for raiz in [destino] + raizes:

        for config in raiz.rglob("adapter_config.json"):

            pasta = config.parent

            if (
                pasta.name == nome
                and (pasta / "adapter_model.safetensors").exists()
            ):
                return str(pasta)

    return None

adaptadores = {
    "default": encontrar_adaptador("adaptador_final"),
    "p04_controle": encontrar_adaptador("p04_controle"),
    "p04_swpc_swwc": encontrar_adaptador("p04_swpc_swwc")
}

faltantes = [
    nome for nome, caminho in adaptadores.items()
    if caminho is None
]

assert not faltantes, (
    "Backups ausentes: " + ", ".join(faltantes)
    + ". Verifique o dataset privado dos adaptadores."
)

print("✅ Três adaptadores encontrados!")

# 5. VERIFICAR SE OS MODELOS JA ESTÃO NA GPU

prontos = (
    "modelo_qlora" in globals()
    and "tokenizer" in globals()
    and hasattr(modelo_qlora, "peft_config")
    and all(
        nome in modelo_qlora.peft_config
        for nome in adaptadores
    )
)

# 6. CARREGAR O LLAMA ORIGINAL

if not prontos:

    MODELO = "meta-llama/Meta-Llama-3-8B-Instruct"

    token = UserSecretsClient().get_secret("HF_TOKEN")

    quantizacao = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    )

    print("\nCarregando Llama 3 original...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODELO,
        token=token
    )

    base = AutoModelForCausalLM.from_pretrained(
        MODELO,
        token=token,
        quantization_config=quantizacao,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager"
    )

    # 7. CARREGAR OS TRÊS ADAPTADORES

    print("\nCarregando adaptadores...", flush=True)

    modelo_qlora = PeftModel.from_pretrained(
        base,
        adaptadores["default"],
        adapter_name="default",
        is_trainable=False
    )

    for nome in ["p04_controle", "p04_swpc_swwc"]:

        modelo_qlora.load_adapter(
            adaptadores[nome],
            adapter_name=nome,
            is_trainable=False
        )

else:
    print("\nModelos já carregados nesta sessão.")

modelo_qlora.eval()
modelo_qlora.config.use_cache = True

# 8. CONFIRMAÇÃO FINAL

print("\n" + "=" * 48)
print("✅ QUATRO MODELOS CARREGADOS!")
print("=" * 48)

print("1. Llama 3 original")
print("2. Piloto 02 — QLoRA linguístico")
print("3. Piloto 04 — Controle")
print("4. Piloto 04 — SWPC/SWWC")

print(
    "\nMemória GPU 0:",
    round(torch.cuda.memory_allocated(0) / 1024**3, 2),
    "GB"
)

print("\n✅ PRONTO PARA EXECUTAR A CÉLULA 2!")
