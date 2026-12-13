# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 7


import torch
import huggingface_hub
import transformers

from huggingface_hub.errors import (
    XetAuthorizationError,
    XetRefreshTokenError
)

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)

print("Hugging Face Hub:", huggingface_hub.__version__)
print("Transformers:", transformers.__version__)
print("CUDA disponível:", torch.cuda.is_available())
print("✅ Bibliotecas funcionando corretamente!")
