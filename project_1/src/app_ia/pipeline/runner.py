"""Orquestra rodadas, processamento Parquet e publicação do modelo final."""

import json
from pathlib import Path
from typing import Any

from src.app_ia.dataset_builder import prepare_training_workspace
from src.app_ia.pipeline.common import (
    discover_parquet_files,
    ensure_round_zip,
    log_step,
    resolve_round_source_model,
)
from src.app_ia.pipeline.config import (
    DEFAULT_DATA_TRAINING_DIR,
    DEFAULT_DB_PATH,
    DEFAULT_MODEL_ROOT,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_PARQUET_DIR,
    MODEL_CATALOG_NAME,
    ROUND_SIZES,
)
from src.app_ia.pipeline.publishing import (
    copy_ollama_model,
    ensure_ollama_available,
    finalize_final,
    finalize_release,
    ollama_model_tag,
    publish_trained_adapter_to_ollama,
)
from src.app_ia.pipeline.common import write_modelfile
from src.app_ia.pipeline.rounds import train_round
from src.app_ia.training import FineTuningConfig


def _record_ollama_model(
    manifest_path: str | Path,
    result: dict[str, Any],
    model_tag: str,
    model_name: str,
) -> None:
    manifest_file = Path(manifest_path)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest["ollama_model"] = model_tag
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    result["ollama_model"] = model_tag
    if "round" in result:
        write_modelfile(Path(result["modelfile"]), result["round"], model_name, source_model=model_tag)


def _publish_snapshot_to_ollama(
    snapshot: dict[str, Any],
    model_name: str,
    timeout: int,
) -> None:
    training = snapshot.get("training", {})
    if training.get("status") != "trained" or training.get("artifact_type") != "peft_adapter":
        raise RuntimeError(f"A rodada {snapshot['round']} não produziu um adaptador PEFT publicável.")
    config = training.get("config", {})
    model_tag = ollama_model_tag(model_name, snapshot["round"])
    publish_trained_adapter_to_ollama(
        {
            "adapter_dir": training["output_dir"],
            "base_model": config["base_model"],
            "precision": training["precision"],
        },
        model_tag,
        model_name,
        timeout=timeout,
    )
    _record_ollama_model(snapshot["manifest"], snapshot, model_tag, model_name)


def _find_previous_adapter(training_model_dir: Path, round_name: str) -> Path | None:
    round_order = list(ROUND_SIZES)
    if round_name not in round_order:
        return None

    current_index = round_order.index(round_name)
    for previous_round in reversed(round_order[:current_index]):
        manifest_path = (
            training_model_dir
            / "snapshots"
            / f"{previous_round}_snapshot"
            / f"{previous_round}_snapshot_manifest.json"
        )
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        training = manifest.get("training", {})
        if training.get("status") != "trained" or training.get("artifact_type") != "peft_adapter":
            continue
        adapter_path = Path(training["output_dir"])
        if not adapter_path.is_absolute():
            adapter_path = (Path.cwd() / adapter_path).resolve()
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"Adaptador da rodada anterior não encontrado: {adapter_path}")
        return adapter_path
    return None


def run_training_pipeline(
    source_dir: Path = DEFAULT_DATA_TRAINING_DIR,
    training_model_dir: Path = DEFAULT_MODEL_ROOT,
    db_path: Path = DEFAULT_DB_PATH,
    rounds: list[str] | None = None,
    model_name: str = "swpc-reinforcement-model",
    train_model: bool = False,
    fine_tuning_config: FineTuningConfig | None = None,
    source_parquet: Path | str | None = None,
    parquet_text_column: str = "text",
    parquet_dir: Path | str | None = None,
    keep_work_artifacts: bool = False,
    export_parquet: bool = False,
    parquet_compression: str = "snappy",
    publish_ollama: bool = False,
    ollama_timeout: int = 1800,
) -> dict[str, Any]:
    selected_rounds = list(rounds) if rounds else list(ROUND_SIZES.keys())
    if publish_ollama and not train_model:
        raise ValueError("--publish-ollama requer --train-model.")
    if publish_ollama:
        ensure_ollama_available()

    origin_display = str(source_parquet) if source_parquet is not None else str(source_dir)
    log_step(
        "PIPELINE INICIADO",
        "Preparando execução do fine-tuning supervisionado",
        source=origin_display,
        output_dir=str(training_model_dir),
        rodadas=selected_rounds,
    )

    training_model_dir.mkdir(parents=True, exist_ok=True)
    if selected_rounds and selected_rounds[0] == next(iter(ROUND_SIZES.keys())):
        prepare_training_workspace(training_model_dir)
    (training_model_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    (training_model_dir / "releases").mkdir(parents=True, exist_ok=True)
    model_catalog = training_model_dir / MODEL_CATALOG_NAME
    model_catalog.write_text("", encoding="utf-8")

    snapshots: list[dict[str, Any]] = []
    previous_adapter_dir = (
        _find_previous_adapter(training_model_dir, selected_rounds[0])
        if train_model and selected_rounds and selected_rounds[0] != next(iter(ROUND_SIZES))
        else None
    )
    for round_name in selected_rounds:
        source_model = resolve_round_source_model(training_model_dir, round_name)
        if source_parquet is not None:
            log_step(
                "RODADA SELECIONADA",
                f"Iniciando processamento da rodada {round_name} a partir de Parquet com base em {source_model}",
                origem=str(source_parquet),
                source_model=source_model,
            )
            result = train_round(
                round_name=round_name,
                zip_path=None,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name=model_name,
                source_model=source_model,
                train_model=train_model,
                fine_tuning_config=fine_tuning_config,
                initial_adapter_dir=previous_adapter_dir,
                parquet_source=source_parquet,
                text_column=parquet_text_column,
                keep_work_artifacts=keep_work_artifacts,
                export_parquet=export_parquet,
                parquet_compression=parquet_compression,
            )
        else:
            zip_path = ensure_round_zip(round_name, source_dir)
            log_step(
                "RODADA SELECIONADA",
                f"Iniciando processamento da rodada {round_name} com base em {source_model}",
                zip=str(zip_path),
                source_model=source_model,
            )
            result = train_round(
                round_name=round_name,
                zip_path=zip_path,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name=model_name,
                source_model=source_model,
                train_model=train_model,
                fine_tuning_config=fine_tuning_config,
                initial_adapter_dir=previous_adapter_dir,
                keep_work_artifacts=keep_work_artifacts,
                export_parquet=export_parquet,
                parquet_compression=parquet_compression,
            )
        snapshots.append(result)
        training = result.get("training", {})
        if publish_ollama:
            _publish_snapshot_to_ollama(result, model_name, ollama_timeout)
        previous_adapter_dir = (
            Path(training["output_dir"])
            if train_model and training.get("status") == "trained"
            else None
        )
        with model_catalog.open("a", encoding="utf-8") as catalog_file:
            catalog_file.write(f"{result['round']}_snapshot\n")

    # Uma fonte explícita preserva o modo de rodada única; a descoberta
    # automática é reservada à pasta padrão de Parquet.
    default_source_dir = Path(source_dir).resolve() == DEFAULT_DATA_TRAINING_DIR.resolve()
    automatic_parquet_dir = Path(parquet_dir) if parquet_dir is not None else (
        DEFAULT_PARQUET_DIR if default_source_dir else None
    )
    parquet_files = (
        []
        if source_parquet is not None or automatic_parquet_dir is None
        else discover_parquet_files(automatic_parquet_dir)
    )

    releases: list[dict[str, Any]] = []
    release_result = finalize_release(
        training_model_dir,
        snapshots,
        model_name,
        release_number=1,
    )
    releases.append(release_result)
    if publish_ollama:
        snapshot_tag = snapshots[-1].get("ollama_model")
        if not snapshot_tag:
            raise RuntimeError("Não há snapshot registrado no Ollama para criar RELEASE_1.")
        release_tag = ollama_model_tag(model_name, release_result["release_name"])
        copy_ollama_model(snapshot_tag, release_tag, timeout=ollama_timeout)
        _record_ollama_model(release_result["manifest"], release_result, release_tag, model_name)
    with model_catalog.open("a", encoding="utf-8") as catalog_file:
        catalog_file.write(f"{release_result['release_name']}\n")

    for index, parquet_file in enumerate(parquet_files, start=2):
        parquet_round = f"parquet_{index - 1:02d}"
        source_model = (
            releases[-1].get("ollama_model")
            or releases[-1].get("base_model")
            or DEFAULT_OLLAMA_MODEL
        )
        result = train_round(
            round_name=parquet_round,
            training_model_dir=training_model_dir,
            db_path=db_path,
            model_name=model_name,
            source_model=source_model,
            train_model=train_model,
            fine_tuning_config=fine_tuning_config,
            initial_adapter_dir=previous_adapter_dir,
            parquet_source=parquet_file,
            text_column=parquet_text_column,
            keep_work_artifacts=keep_work_artifacts,
            export_parquet=export_parquet,
            parquet_compression=parquet_compression,
        )
        snapshots.append(result)
        training = result.get("training", {})
        if publish_ollama:
            _publish_snapshot_to_ollama(result, model_name, ollama_timeout)
        previous_adapter_dir = (
            Path(training["output_dir"])
            if train_model and training.get("status") == "trained"
            else None
        )
        with model_catalog.open("a", encoding="utf-8") as catalog_file:
            catalog_file.write(f"{result['round']}_snapshot\n")
        release_result = finalize_release(
            training_model_dir,
            snapshots,
            model_name,
            release_number=index,
            previous_release=releases[-1],
        )
        releases.append(release_result)
        if publish_ollama:
            snapshot_tag = snapshots[-1].get("ollama_model")
            if not snapshot_tag:
                raise RuntimeError(f"Não há snapshot registrado no Ollama para criar {release_result['release_name']}.")
            release_tag = ollama_model_tag(model_name, release_result["release_name"])
            copy_ollama_model(snapshot_tag, release_tag, timeout=ollama_timeout)
            _record_ollama_model(release_result["manifest"], release_result, release_tag, model_name)
        with model_catalog.open("a", encoding="utf-8") as catalog_file:
            catalog_file.write(f"{release_result['release_name']}\n")

    final_result = finalize_final(training_model_dir, releases[-1], model_name, releases)
    if publish_ollama:
        release_tag = releases[-1].get("ollama_model")
        if not release_tag:
            raise RuntimeError("Não há release registrada no Ollama para criar FINAL.")
        final_tag = ollama_model_tag(model_name, final_result["name"])
        copy_ollama_model(release_tag, final_tag, timeout=ollama_timeout)
        _record_ollama_model(final_result["manifest"], final_result, final_tag, model_name)
    with model_catalog.open("a", encoding="utf-8") as catalog_file:
        catalog_file.write(f"{final_result['name']}\n")

    if not keep_work_artifacts:
        work_dir = training_model_dir / "work"
        if work_dir.exists() and not any(work_dir.iterdir()):
            work_dir.rmdir()

    log_step(
        "PIPELINE CONCLUÍDO",
        "Fine-tuning supervisionado finalizado com sucesso",
        rodadas_executadas=selected_rounds,
        snapshots=len(snapshots),
        releases=[release["release_name"] for release in releases],
        final=str(final_result["modelfile"]),
    )
    return {
        "source_dir": str(source_dir),
        "source_parquet": str(source_parquet) if source_parquet is not None else None,
        "training_model_dir": str(training_model_dir),
        "rounds_processed": selected_rounds,
        "snapshots": snapshots,
        "release": release_result,
        "releases": releases,
        "parquet_files": [str(path) for path in parquet_files],
        "final": final_result,
    }
