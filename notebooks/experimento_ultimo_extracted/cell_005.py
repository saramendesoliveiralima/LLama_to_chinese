# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 5


import importlib.metadata as md

print("Transformers:", md.version("transformers"))
print("Hugging Face Hub:", md.version("huggingface-hub"))
print("BitsAndBytes:", md.version("bitsandbytes"))

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

print("✅ Bibliotecas carregadas corretamente!")
