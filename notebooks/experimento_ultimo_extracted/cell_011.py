# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 11


import sys
import importlib
import torch

# Limpar da memória todos os módulos antigos
# do Hugging Face Hub e do Transformers.
pacotes = ("huggingface_hub", "transformers")

modulos = [
    nome for nome in list(sys.modules)
    if any(
        nome == pacote or nome.startswith(pacote + ".")
        for pacote in pacotes
    )
]

for nome in modulos:
    sys.modules.pop(nome, None)

importlib.invalidate_caches()

print(f"Módulos antigos retirados do cache: {len(modulos)}")

# Importar novamente a partir dos arquivos instalados
from huggingface_hub import hf_hub_download
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

print("\n✅ TRANSFORMERS FUNCIONANDO!")
print("CUDA disponível:", torch.cuda.is_available())
print("GPUs:", torch.cuda.device_count())
