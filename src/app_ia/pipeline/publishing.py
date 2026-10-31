"""Publicação de releases e do artefato final do pipeline."""

import json
import re
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.app_ia.pipeline.common import log_step, write_modelfile


def ollama_model_tag(model_name: str, artifact_name: str) -> str:
    safe_model_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", model_name).strip("-._").lower()
    safe_artifact_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", artifact_name).strip("-._").lower()
    if not safe_model_name or not safe_artifact_name:
        raise ValueError("O nome do modelo e do artefato devem conter caracteres válidos para tags Ollama.")
    return f"{safe_model_name}:{safe_artifact_name}"


def ensure_ollama_available(timeout: int = 15) -> None:
    if shutil.which("ollama") is None:
        raise FileNotFoundError("O executável 'ollama' não foi encontrado no PATH.")

    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("O Ollama não respondeu à verificação de disponibilidade.") from exc
    if result.returncode != 0:
        raise RuntimeError(f"O Ollama não está disponível: {result.stderr.strip()}")
    try:
        create_help = subprocess.run(
            ["ollama", "create", "--help"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("O comando de criação do Ollama não respondeu à verificação.") from exc
    if create_help.returncode != 0 or "--experimental" not in create_help.stdout:
        raise RuntimeError(
            "A publicação de Safetensors requer uma versão do Ollama cujo comando "
            "`ollama create --help` mostre a opção --experimental."
        )


def publish_trained_adapter_to_ollama(
    trained_model: dict[str, Any],
    model_tag: str,
    model_name: str,
    timeout: int = 1800,
) -> str:
    required = ("adapter_dir", "base_model", "precision")
    if any(not trained_model.get(key) for key in required):
        raise ValueError("Metadados do adaptador incompletos para publicação no Ollama.")

    try:
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Publicar adaptadores treinados no Ollama requer torch, transformers e peft instalados."
        ) from exc

    precision = trained_model["precision"]
    torch_dtypes = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if precision not in torch_dtypes:
        raise ValueError(f"Precisão não suportada para exportação Ollama: {precision}")

    model_kwargs: dict[str, Any] = {"torch_dtype": torch_dtypes[precision]}
    if torch.cuda.is_available():
        model_kwargs["device_map"] = "auto"

    with tempfile.TemporaryDirectory(prefix="llama-to-ollama-") as temporary_dir:
        temporary_root = Path(temporary_dir)
        export_dir = temporary_root / "merged_model"
        base_model = AutoModelForCausalLM.from_pretrained(
            trained_model["base_model"],
            **model_kwargs,
        )
        adapted_model = PeftModel.from_pretrained(base_model, trained_model["adapter_dir"])
        merged_model = adapted_model.merge_and_unload()
        merged_model.save_pretrained(export_dir, safe_serialization=True)
        tokenizer = AutoTokenizer.from_pretrained(trained_model["base_model"])
        tokenizer.save_pretrained(export_dir)

        modelfile_path = temporary_root / "Modelfile"
        modelfile_path.write_text(
            f"FROM {export_dir.resolve()}\n"
            "TEMPLATE \"\"\"\n"
            "{{ .Prompt }}\n"
            "\"\"\"\n"
            f"SYSTEM \"Modelo ajustado por fine-tuning supervisionado: {model_name}.\"\n"
            "PARAMETER temperature 0.1\n"
            "PARAMETER top_k 40\n"
            "PARAMETER top_p 0.9\n",
            encoding="utf-8",
        )

        try:
            result = subprocess.run(
                ["ollama", "create", model_tag, "--experimental", "-f", str(modelfile_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Tempo limite ao criar o modelo Ollama {model_tag}.") from exc
        if result.returncode != 0:
            raise RuntimeError(
                f"Falha ao criar o modelo Ollama {model_tag}: {result.stderr.strip()}"
            )

    return model_tag


def copy_ollama_model(source_tag: str, target_tag: str, timeout: int = 300) -> str:
    try:
        result = subprocess.run(
            ["ollama", "cp", source_tag, target_tag],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError(f"Tempo limite ao copiar o modelo Ollama {source_tag} para {target_tag}.") from exc
    if result.returncode != 0:
        raise RuntimeError(
            f"Falha ao criar o alias Ollama {target_tag} a partir de {source_tag}: {result.stderr.strip()}"
        )
    return target_tag


def _trained_model_metadata(snapshot: dict[str, Any]) -> dict[str, Any] | None:
    training = snapshot.get("training", {})
    config = training.get("config", {})
    if training.get("status") != "trained" or training.get("artifact_type") != "peft_adapter":
        return None

    return {
        "adapter_dir": training["output_dir"],
        "base_model": config["base_model"],
        "method": training["method"],
        "precision": training["precision"],
    }


def finalize_release(
    training_model_dir: Path,
    snapshots: list[dict[str, Any]],
    model_name: str = "swpc-reinforcement-model",
    release_number: int = 1,
    previous_release: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not snapshots:
        raise ValueError("Não é possível gerar uma release sem snapshots")

    release_name = f"RELEASE_{release_number}"
    release_dir = training_model_dir / "releases" / release_name
    release_dir.mkdir(parents=True, exist_ok=True)

    latest_snapshot = snapshots[-1]
    release_modelfile = release_dir / f"Modelfile.{release_name}"
    source_model = (
        latest_snapshot.get("ollama_model")
        or latest_snapshot.get("metadata", {}).get("base_model")
    )
    write_modelfile(
        release_modelfile,
        release_name,
        model_name,
        source_model=source_model,
    )

    release_manifest = {
        "model_name": model_name,
        "release_name": release_name,
        "release_number": release_number,
        "rounds": [snapshot["round"] for snapshot in snapshots],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_snapshot": latest_snapshot["snapshot_dir"],
        "base_model": source_model,
        "trained_model": _trained_model_metadata(latest_snapshot),
        "modelfile": str(release_modelfile),
        "previous_release": previous_release,
    }
    release_manifest_path = release_dir / f"{release_name}_manifest.json"
    release_manifest_path.write_text(
        json.dumps(release_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    # Mantém os nomes usados pelo pipeline anterior para consumidores legados.
    (release_dir / "Modelfile.release").write_text(
        release_modelfile.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (release_dir / "release_manifest.json").write_text(
        release_manifest_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    log_step(
        "RELEASE GERADA",
        f"Artefato {release_name} pronto para uso com Ollama",
        release_dir=str(release_dir),
        modelfile=str(release_modelfile),
        rounds=[snapshot["round"] for snapshot in snapshots],
    )
    return {
        "release_dir": str(release_dir),
        "modelfile": str(release_modelfile),
        "manifest": str(release_manifest_path),
        "snapshots_used": [snapshot["round"] for snapshot in snapshots],
        "release_name": release_name,
        "release_number": release_number,
        "base_model": source_model,
        "trained_model": release_manifest["trained_model"],
    }


def finalize_final(
    training_model_dir: Path,
    latest_release: dict[str, Any],
    model_name: str = "swpc-reinforcement-model",
    releases: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Publica o modelo acumulado após o último arquivo Parquet."""
    final_dir = training_model_dir / "final" / "FINAL"
    final_dir.mkdir(parents=True, exist_ok=True)
    final_modelfile = final_dir / "Modelfile.FINAL"
    write_modelfile(
        final_modelfile,
        "FINAL",
        model_name,
        source_model=latest_release.get("ollama_model") or latest_release.get("base_model"),
    )
    final_manifest = {
        "model_name": model_name,
        "name": "FINAL",
        "base_release": latest_release["release_name"],
        "releases": [release["release_name"] for release in (releases or [latest_release])],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "trained_model": latest_release.get("trained_model"),
        "modelfile": str(final_modelfile),
    }
    manifest_path = final_dir / "FINAL_manifest.json"
    manifest_path.write_text(
        json.dumps(final_manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return {
        "name": "FINAL",
        "final_dir": str(final_dir),
        "modelfile": str(final_modelfile),
        "manifest": str(manifest_path),
    }
