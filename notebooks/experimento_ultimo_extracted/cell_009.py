# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 9


import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)
from kaggle_secrets import UserSecretsClient

print("✅ Transformers funcionando!")
print("CUDA disponível:", torch.cuda.is_available())
print("Quantidade de GPUs:", torch.cuda.device_count())
