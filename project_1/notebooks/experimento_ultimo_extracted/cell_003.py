# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 3


from kaggle_secrets import UserSecretsClient
from huggingface_hub import hf_hub_download

modelo = "meta-llama/Meta-Llama-3-8B-Instruct"

try:
    token = UserSecretsClient().get_secret("HF_TOKEN")

    hf_hub_download(
        repo_id=modelo,
        filename="config.json",
        token=token
    )

    print("✅ Acesso ao Llama 3 autorizado!")

except Exception as e:
    print("❌ Erro:", type(e).__name__)
