# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 17


import json
import importlib.util
from pathlib import Path

# Conferir dados de treinamento
arquivos = list(Path("/kaggle/input").rglob(
    "piloto02_rev1_pt_zh_treino.jsonl"
))

assert len(arquivos) == 1, "Arquivo de treinamento não encontrado."

with arquivos[0].open(encoding="utf-8") as f:
    dados_treino = [
        json.loads(linha)
        for linha in f if linha.strip()
    ]

print("Exemplos de treinamento:", len(dados_treino))
print("PEFT instalado:", importlib.util.find_spec("peft") is not None)

if importlib.util.find_spec("peft") is not None:

    from peft import (
        LoraConfig,
        get_peft_model,
        prepare_model_for_kbit_training
    )

    modelo.config.use_cache = False

    modelo = prepare_model_for_kbit_training(
        modelo,
        use_gradient_checkpointing=True
    )

    config_lora = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        target_modules=[
            "q_proj", "k_proj",
            "v_proj", "o_proj"
        ],
        bias="none",
        task_type="CAUSAL_LM"
    )

    modelo_qlora = get_peft_model(modelo, config_lora)

    print("\n✅ QLoRA PREPARADO!")
    modelo_qlora.print_trainable_parameters()

else:
    print("\n⚠️ Precisamos instalar o PEFT antes de continuar.")
