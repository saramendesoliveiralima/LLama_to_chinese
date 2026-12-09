# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 10


import importlib
import huggingface_hub.errors as hub_errors

print("Classe antes:", hasattr(hub_errors, "XetAuthorizationError"))

# Recarrega o módulo a partir do arquivo instalado
importlib.invalidate_caches()
importlib.reload(hub_errors)

print("Classe depois:", hasattr(hub_errors, "XetAuthorizationError"))

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

import torch

print("\n✅ TRANSFORMERS FUNCIONANDO!")
print("CUDA:", torch.cuda.is_available())
print("GPUs:", torch.cuda.device_count())
