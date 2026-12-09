"""Execucao de fine-tuning causal com dependencias carregadas sob demanda."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from importlib import import_module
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
    """Configuracao reproduzivel para fine-tuning com LoRA ou QLoRA."""

    base_model: str = "meta-llama/Meta-Llama-3-8B"
    method: str = "lora"
    epochs: float = 1.0
    max_length: int = 1024
    logging_steps: int = 10
    save_strategy: str = "epoch"
    precision: str = "auto"
    eval_split_ratio: float = 0.1
    seed: int = 42
    lora_rank: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lr_scheduler_type: str = "linear"
    warmup_steps: int | None = None
    optim: str = "adamw_torch"
    max_grad_norm: float = 1.0
    save_total_limit: int | None = None
    load_best_model_at_end: bool = False
    lora_target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )
    gradient_checkpointing: bool = True
    weights: TrainingWeights = field(default_factory=TrainingWeights)

    def __post_init__(self) -> None:
        if self.method not in {"lora", "qlora"}:
            raise ValueError("method deve ser 'lora' ou 'qlora'")
        if self.precision not in {"auto", "fp32", "fp16", "bf16"}:
            raise ValueError("precision deve ser 'auto', 'fp32', 'fp16' ou 'bf16'")
        if not 0 < self.eval_split_ratio < 1:
            raise ValueError("eval_split_ratio deve estar entre 0 e 1")
        if self.epochs <= 0 or self.max_length <= 0 or self.logging_steps <= 0:
            raise ValueError("epochs, max_length e logging_steps devem ser positivos")
        if self.lora_rank <= 0 or self.lora_alpha <= 0:
            raise ValueError("lora_rank e lora_alpha devem ser positivos")
        if not 0 <= self.lora_dropout < 1:
            raise ValueError("lora_dropout deve estar entre 0 e 1")
        if not self.lora_target_modules:
            raise ValueError("lora_target_modules deve conter pelo menos um módulo")


class FineTuningEngine:
    """Treina e salva um adaptador LoRA/QLoRA a partir de um dataset JSONL.

    Transformers e datasets sao importados somente quando ``train`` e chamado,
    permitindo que o pipeline de dataset continue funcionando em ambientes sem
    GPU ou sem os extras de treinamento instalados. QLoRA requer CUDA e
    bitsandbytes; os artefatos salvos pelo PEFT são adaptadores, não o modelo base.
    """

    def __init__(self, config: FineTuningConfig | None = None) -> None:
        self.config = config or FineTuningConfig()

    def train(
        self,
        dataset_path: Path | str,
        output_dir: Path | str,
        initial_adapter_dir: Path | str | None = None,
    ) -> dict[str, Any]:
        try:
            from datasets import load_dataset
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
                DataCollatorForLanguageModeling,
                Trainer,
                TrainingArguments,
            )
        except ImportError as exc:
            raise RuntimeError(
                "LoRA/QLoRA requer transformers e datasets instalados. "
                "Execute `pip install -r requirements.txt`."
            ) from exc

        dataset_path = Path(dataset_path)
        output_dir = Path(output_dir).resolve()
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset de fine-tuning nao encontrado: {dataset_path}")

        if self.config.method == "qlora" and not torch.cuda.is_available():
            raise RuntimeError("QLoRA requer uma GPU CUDA disponivel; use --finetuning-method lora para LoRA.")

        use_cuda = torch.cuda.is_available()
        if self.config.precision == "auto":
            precision = "bf16" if use_cuda and torch.cuda.is_bf16_supported() else ("fp16" if use_cuda else "fp32")
        else:
            precision = self.config.precision
        if precision in {"fp16", "bf16"} and not use_cuda:
            raise RuntimeError(f"A precisao {precision} requer uma GPU CUDA disponivel.")
        if precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("A precisao bf16 foi solicitada, mas a GPU CUDA nao oferece suporte a bfloat16.")
        try:
            from peft import LoraConfig, PeftConfig, PeftModel, TaskType, get_peft_model
        except ImportError as exc:
            raise RuntimeError(
                "LoRA/QLoRA requer peft instalado. Execute `pip install -r requirements.txt`."
            ) from exc
        adapter_path = Path(initial_adapter_dir) if initial_adapter_dir is not None else None
        if adapter_path is not None:
            if not adapter_path.is_dir():
                raise FileNotFoundError(f"Adaptador inicial não encontrado: {adapter_path}")
            previous_config = PeftConfig.from_pretrained(adapter_path)
            previous_base_model = previous_config.base_model_name_or_path
            if previous_base_model and previous_base_model != self.config.base_model:
                raise ValueError(
                    "O adaptador anterior usa outro modelo-base: "
                    f"{previous_base_model!r} != {self.config.base_model!r}"
                )
        compute_dtype = {
            "fp32": torch.float32,
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
        }[precision]

        tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        is_parquet = dataset_path.suffix.lower() == ".parquet"
        dataset_format = "parquet" if is_parquet else "json"
        raw_dataset = load_dataset(dataset_format, data_files=str(dataset_path), split="train")
        if len(raw_dataset) == 0:
            raise ValueError(f"O dataset de fine-tuning não contém exemplos: {dataset_path}")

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
        dataset_size = len(tokenized_dataset)
        if dataset_size >= 2:
            split_dataset = tokenized_dataset.train_test_split(
                test_size=self.config.eval_split_ratio,
                seed=self.config.seed,
            )
            train_dataset = split_dataset["train"]
            eval_dataset = split_dataset["test"]
        else:
            train_dataset = tokenized_dataset
            eval_dataset = None

        model_load_kwargs: dict[str, Any] = {"torch_dtype": compute_dtype}
        if self.config.method == "qlora":
            try:
                import_module("bitsandbytes")
            except ImportError as exc:
                raise RuntimeError("QLoRA requer bitsandbytes instalado. Execute `pip install -r requirements.txt`.") from exc
            model_load_kwargs.update(
                {
                    "quantization_config": BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=compute_dtype,
                    ),
                    "device_map": "auto",
                }
            )
        model = AutoModelForCausalLM.from_pretrained(self.config.base_model, **model_load_kwargs)
        model.config.pad_token_id = tokenizer.pad_token_id
        if self.config.gradient_checkpointing:
            model.config.use_cache = False
        if self.config.method == "qlora":
            from peft import prepare_model_for_kbit_training

            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=self.config.gradient_checkpointing,
            )
        elif self.config.gradient_checkpointing:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()

        if adapter_path is not None:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=self.config.lora_rank,
                    lora_alpha=self.config.lora_alpha,
                    lora_dropout=self.config.lora_dropout,
                    target_modules=list(self.config.lora_target_modules),
                    bias="none",
                ),
            )
        output_dir.mkdir(parents=True, exist_ok=True)

        arguments = TrainingArguments(
            output_dir=str(output_dir),
            num_train_epochs=self.config.epochs,
            learning_rate=self.config.weights.learning_rate,
            per_device_train_batch_size=self.config.weights.batch_size,
            gradient_accumulation_steps=self.config.weights.gradient_accumulation_steps,
            warmup_ratio=self.config.weights.warmup_ratio,
            warmup_steps=self.config.warmup_steps,
            lr_scheduler_type=self.config.lr_scheduler_type,
            optim=self.config.optim,
            max_grad_norm=self.config.max_grad_norm,
            save_total_limit=self.config.save_total_limit,
            load_best_model_at_end=self.config.load_best_model_at_end,
            logging_steps=self.config.logging_steps,
            save_strategy=self.config.save_strategy,
            eval_strategy="epoch" if eval_dataset is not None else "no",
            fp16=precision == "fp16",
            bf16=precision == "bf16",
            gradient_checkpointing=self.config.gradient_checkpointing,
            seed=self.config.seed,
            report_to="none",
            remove_unused_columns=False,
        )
        trainer = Trainer(
            model=model,
            args=arguments,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
        result = trainer.train()
        evaluation_metrics = trainer.evaluate() if eval_dataset is not None else {}
        trainer.save_model(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

        metrics = {key: value for key, value in result.metrics.items() if isinstance(value, (str, int, float))}
        metrics.update(
            {
                key: value
                for key, value in evaluation_metrics.items()
                if isinstance(value, (str, int, float))
            }
        )
        eval_loss = evaluation_metrics.get("eval_loss")
        if isinstance(eval_loss, (int, float)):
            try:
                metrics["eval_perplexity"] = math.exp(eval_loss)
            except OverflowError:
                metrics["eval_perplexity"] = None
        metadata = {
            "status": "trained",
            "method": self.config.method,
            "artifact_type": "peft_adapter",
            "dataset": str(dataset_path),
            "output_dir": str(output_dir),
            "initial_adapter_dir": str(initial_adapter_dir) if initial_adapter_dir is not None else None,
            "training_examples": len(train_dataset),
            "validation_examples": len(eval_dataset) if eval_dataset is not None else 0,
            "precision": precision,
            "config": asdict(self.config),
            "metrics": metrics,
        }
        (output_dir / "training_manifest.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return metadata