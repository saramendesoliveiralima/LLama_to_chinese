"""Execucao de fine-tuning causal com dependencias carregadas sob demanda."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TrainingWeights:
    """Pesos e formulas numericas usadas pelo otimizador."""

    learning_rate: float = 2e-5
    batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.03

    def __post_init__(self) -> None:
        if self.learning_rate <= 0 or self.batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("learning_rate, batch_size e gradient_accumulation_steps devem ser positivos")
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError("warmup_ratio deve estar entre 0 e 1")

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.gradient_accumulation_steps

    def warmup_steps(self, total_steps: int) -> int:
        """Calcula passos de aquecimento proporcional ao total da rodada."""
        return math.ceil(max(0, total_steps) * self.warmup_ratio)

    def learning_rate_at(self, step: int, total_steps: int) -> float:
        """Aplica warmup linear e decaimento linear apos o aquecimento."""
        if total_steps <= 0:
            return 0.0
        warmup = self.warmup_steps(total_steps)
        if warmup and step < warmup:
            return self.learning_rate * max(0.0, step / warmup)
        remaining = max(0, total_steps - step)
        span = max(1, total_steps - warmup)
        return self.learning_rate * min(1.0, remaining / span)


@dataclass(frozen=True)
class FineTuningConfig:
    """Configuracao reproduzivel para uma rodada de fine-tuning."""

    base_model: str = "meta-llama/Meta-Llama-3-8B"
    epochs: float = 1.0
    max_length: int = 1024
    logging_steps: int = 10
    save_strategy: str = "epoch"
    fp16: bool = False
    bf16: bool = False
    weights: TrainingWeights = field(default_factory=TrainingWeights)


class FineTuningEngine:
    """Treina e salva um modelo causal a partir do JSONL em formato chat.

    Transformers e datasets sao importados somente quando ``train`` e chamado,
    permitindo que o pipeline de dataset continue funcionando em ambientes sem
    GPU ou sem os extras de treinamento instalados.
    """

    def __init__(self, config: FineTuningConfig | None = None) -> None:
        self.config = config or FineTuningConfig()

    def train(self, dataset_path: Path | str, output_dir: Path | str) -> dict[str, Any]:
        try:
            from datasets import load_dataset
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                DataCollatorForLanguageModeling,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Treinamento real requer transformers e datasets instalados. "
                "Execute `pip install -r requirements.txt`."
            ) from exc

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir)
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset de fine-tuning nao encontrado: {dataset_path}")

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        is_parquet = dataset_path.suffix.lower() == ".parquet"
        dataset_format = "parquet" if is_parquet else "json"
        raw_dataset = load_dataset(dataset_format, data_files=str(dataset_path), split="train")

        def format_example(example: dict[str, Any]) -> dict[str, str]:
            if "messages" in example and example["messages"]:
                messages = example.get("messages", [])
                if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
                    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                else:
                    text = "\n".join(f"{item['role']}: {item['content']}" for item in messages)
                return {"text": text}
            elif "text" in example and example["text"]:
                return {"text": str(example["text"])}
            raise ValueError("Exemplo do dataset deve conter a coluna 'messages' ou 'text'")

        text_dataset = raw_dataset.map(format_example, remove_columns=raw_dataset.column_names)

        def tokenize(batch: dict[str, list[str]]) -> dict[str, Any]:
            return tokenizer(
                batch["text"],
                truncation=True,
                max_length=self.config.max_length,
                padding=False,
            )

        tokenized_dataset = text_dataset.map(tokenize, batched=True, remove_columns=["text"])
        model = AutoModelForCausalLM.from_pretrained(self.config.base_model)
        model.config.pad_token_id = tokenizer.pad_token_id
        output_dir.mkdir(parents=True, exist_ok=True)

        arguments = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.epochs,
            learning_rate=self.config.weights.learning_rate,
            per_device_train_batch_size=self.config.weights.batch_size,
            gradient_accumulation_steps=self.config.weights.gradient_accumulation_steps,
            warmup_ratio=self.config.weights.warmup_ratio,
            logging_steps=self.config.logging_steps,
            save_strategy=self.config.save_strategy,
            fp16=self.config.fp16,
            bf16=self.config.bf16,
            report_to="none",
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=arguments,
            train_dataset=tokenized_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        result = trainer.train()
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        metrics = {key: value for key, value in result.metrics.items() if isinstance(value, (str, int, float))}
        metadata = {"status": "trained", "dataset": str(dataset_path), "output_dir": str(output_dir), "config": asdict(self.config), "metrics": metrics}
        (output_dir / "training_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return metadata