# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 12


import torch
from kaggle_secrets import UserSecretsClient
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

MODELO = "meta-llama/Meta-Llama-3-8B-Instruct"
token = UserSecretsClient().get_secret("HF_TOKEN")

config_4bits = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)

print("1. Carregando tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODELO,
    token=token
)

print("2. Carregando Llama 3 em 4 bits...")

modelo = AutoModelForCausalLM.from_pretrained(
    MODELO,
    token=token,
    quantization_config=config_4bits,
    device_map={"": 0},
    dtype=torch.float16,
    low_cpu_mem_usage=True,
    attn_implementation="eager"
)

modelo.eval()

print("\n✅ LLAMA 3 CARREGADO!")
print("GPU:", torch.cuda.get_device_name(0))
print(
    "Memória utilizada:",
    round(torch.cuda.memory_allocated(0) / 1024**3, 2),
    "GB"
)
