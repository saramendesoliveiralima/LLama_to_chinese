"""Publicação de releases e do artefato final do pipeline."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.app_ia.pipeline.common import log_step, write_modelfile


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
    write_modelfile(
        release_modelfile,
        latest_snapshot["round"],
        model_name,
        source_model=latest_snapshot["modelfile"],
    )

    release_manifest = {
        "model_name": model_name,
        "release_name": release_name,
        "release_number": release_number,
        "rounds": [snapshot["round"] for snapshot in snapshots],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_snapshot": latest_snapshot["snapshot_dir"],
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
        source_model=latest_release["modelfile"],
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
