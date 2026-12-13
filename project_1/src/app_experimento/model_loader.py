"""Carregamento seguro do modelo-base usado pelos pilotos."""

from __future__ import annotations

import os
import argparse
import json
from pathlib import Path
from typing import Any


BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"


def resolve_hf_token(explicit_token: str | None = None) -> str:
    token = explicit_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return token
    except Exception:
        pass
    raise RuntimeError("Configure HF_TOKEN no ambiente, nos secrets do Kaggle ou passe --hf-token.")


def load_llama3_4bit(
    model_id: str = BASE_MODEL,
    hf_token: str | None = None,
) -> dict[str, Any]:
    try:
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
    except ImportError as exc:
        raise RuntimeError(
            "O carregamento NF4 requer torch, transformers e bitsandbytes."
        ) from exc

    if not torch.cuda.is_available():
        raise RuntimeError("O modelo QLoRA requer uma GPU CUDA.")

    token = resolve_hf_token(hf_token)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=token,
        quantization_config=quantization,
        device_map={"": 0},
        dtype=torch.float16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
    )
    model.eval()
    return {
        "model": model,
        "tokenizer": tokenizer,
        "model_id": model_id,
        "quantization": "NF4",
        "gpu": torch.cuda.get_device_name(0),
        "memory_gb": round(torch.cuda.memory_allocated(0) / 1024**3, 2),
    }


def load_adapter(
    adapter_dir: Path | str,
    model_id: str = BASE_MODEL,
    hf_token: str | None = None,
) -> dict[str, Any]:
    adapter_dir = Path(adapter_dir).resolve()
    if not adapter_dir.is_dir():
        raise FileNotFoundError(f"Adaptador nao encontrado: {adapter_dir}")
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json ausente em {adapter_dir}")

    try:
        from peft import PeftModel
    except ImportError as exc:
        raise RuntimeError("Carregar adaptadores requer peft instalado.") from exc

    loaded = load_llama3_4bit(model_id, hf_token)
    loaded["model"] = PeftModel.from_pretrained(loaded["model"], str(adapter_dir))
    loaded["model"].eval()
    loaded["adapter_dir"] = str(adapter_dir)
    return loaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Carrega o Llama 3 base em 4 bits.")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--adapter", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loaded = (
        load_adapter(args.adapter, args.model, args.hf_token)
        if args.adapter
        else load_llama3_4bit(args.model, args.hf_token)
    )
    print(json.dumps({
        "model_id": loaded["model_id"],
        "quantization": loaded["quantization"],
        "gpu": loaded["gpu"],
        "memory_gb": loaded["memory_gb"],
        "adapter_dir": loaded.get("adapter_dir"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
