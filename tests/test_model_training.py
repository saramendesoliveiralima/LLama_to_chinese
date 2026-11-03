"""Testes unitários para o pipeline de treinamento em etapas."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from src.app_ia.training_pipeline import (
    build_ollama_modelfile,
    clean_work_dir,
    cleanup_round_staging,
    ensure_round_zip,
    extract_txt_from_zip,
    finalize_release,
    log_step,
    parse_args,
    run_training_pipeline,
    train_round,
    write_modelfile,
)
from src.app_ia.pipeline.publishing import (
    copy_ollama_model,
    ensure_ollama_available,
    finalize_final,
    ollama_model_tag,
    publish_trained_adapter_to_ollama,
)
from src.app_ia.pipeline.common import build_progress_callback, resolve_round_source_model
from src.app_ia.pipeline.runner import _find_previous_adapter
from src.app_organizer.organizar_pasta_de_treinamento import DATASET_SIZES, organize_training_data
from src.app_ia.training import FineTuningConfig, FineTuningEngine, TrainingWeights
import pyarrow as pa
import pyarrow.parquet as pq


def create_mock_swpc_db(db_path: Path) -> None:
    """Cria um banco SQLite com esquema mínimo de SWPC para testes."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE hanzi (
                hanzi_id INTEGER PRIMARY KEY,
                character_char TEXT
            );
            CREATE TABLE swpc_code (
                code_id INTEGER PRIMARY KEY,
                component_char TEXT
            );
            CREATE TABLE hanzi_swpc (
                hanzi_id INTEGER,
                code_id INTEGER,
                position INTEGER
            );
            INSERT INTO hanzi (hanzi_id, character_char) VALUES (1, '水'), (2, '木');
            INSERT INTO swpc_code (code_id, component_char) VALUES (10, '水'), (20, '木');
            INSERT INTO hanzi_swpc (hanzi_id, code_id, position) VALUES (1, 10, 1), (2, 20, 1);
            """
        )


class ModelTrainingTest(unittest.TestCase):
    def test_find_previous_adapter_skips_untrained_snapshots_and_finds_latest_trained(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            snapshot_root = root / "snapshots"
            untrained_manifest = snapshot_root / "dt1_snapshot" / "dt1_snapshot_manifest.json"
            untrained_manifest.parent.mkdir(parents=True)
            untrained_manifest.write_text(
                json.dumps({"training": {"status": "not_trained"}}),
                encoding="utf-8",
            )
            adapter_dir = snapshot_root / "dt2_snapshot" / "adapter"
            adapter_dir.mkdir(parents=True)
            trained_manifest = snapshot_root / "dt2_snapshot" / "dt2_snapshot_manifest.json"
            trained_manifest.write_text(
                json.dumps(
                    {
                        "training": {
                            "status": "trained",
                            "artifact_type": "peft_adapter",
                            "output_dir": str(adapter_dir),
                        }
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(_find_previous_adapter(root, "dt4"), adapter_dir)
            self.assertIsNone(_find_previous_adapter(root, "dt1"))
            self.assertIsNone(_find_previous_adapter(root, "unknown"))

    def test_find_previous_adapter_reports_missing_adapter_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest = root / "snapshots" / "dt1_snapshot" / "dt1_snapshot_manifest.json"
            manifest.parent.mkdir(parents=True)
            manifest.write_text(
                json.dumps(
                    {
                        "training": {
                            "status": "trained",
                            "artifact_type": "peft_adapter",
                            "output_dir": str(root / "missing-adapter"),
                        }
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(FileNotFoundError, "Adaptador da rodada anterior"):
                _find_previous_adapter(root, "dt2")

    def test_log_step_executes_without_errors(self) -> None:
        # Garante que log_step formata e imprime métricas sem exceções
        log_step("TESTE", "Executando passo de teste", metric1=10, metric2="ok")

    def test_clean_work_dir_removes_old_files_and_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir) / "work"
            sub = work_dir / "old_sub"
            sub.mkdir(parents=True)
            (sub / "nested.txt").write_text("nested", encoding="utf-8")
            (work_dir / "file.txt").write_text("file", encoding="utf-8")

            cleaned = clean_work_dir(work_dir)
            self.assertEqual(cleaned, work_dir)
            self.assertTrue(work_dir.exists())
            self.assertEqual(list(work_dir.iterdir()), [])

    def test_cleanup_round_staging_removes_round_dir_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            work_dir = Path(temp_dir) / "work"
            work_dir.mkdir(parents=True)
            extracted_dir = work_dir / "dt1"
            extracted_dir.mkdir(parents=True)
            (extracted_dir / "0001.txt").write_text("txt", encoding="utf-8")

            extra_file = work_dir / "temp.json"
            extra_file.write_text("{}", encoding="utf-8")
            extra_dir = work_dir / "sub_temp"
            extra_dir.mkdir()

            cleanup_round_staging(
                work_dir=work_dir,
                round_name="dt1",
                extracted_dir=extracted_dir,
                artifacts=[extra_file, extra_dir],
            )
            self.assertFalse(extracted_dir.exists())
            self.assertFalse(extra_file.exists())
            self.assertFalse(extra_dir.exists())

    def test_progress_callback_reports_only_new_ten_percent_steps(self) -> None:
        progress = build_progress_callback()
        stdout = StringIO()
        with redirect_stdout(stdout):
            progress(1, 0)
            progress(1, 10)
            progress(2, 10)
            progress(2, 10)
            progress(10, 10)
            progress(11, 10)

        output = stdout.getvalue()
        self.assertIn("progresso:", output)
        self.assertIn("10%", output)
        self.assertIn("20%", output)
        self.assertIn("100%", output)
        self.assertEqual(output.count("10%"), 1)

    def test_resolve_round_source_model_uses_release_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            self.assertEqual(resolve_round_source_model(root, "dt1"), "llama3:8b")
            self.assertEqual(resolve_round_source_model(root, "dt2"), "llama3:8b")

            release_manifest = root / "releases" / "RELEASE_1" / "RELEASE_1_manifest.json"
            release_manifest.parent.mkdir(parents=True)
            release_manifest.write_text(
                json.dumps({"ollama_model": "release-model:tag"}),
                encoding="utf-8",
            )
            self.assertEqual(resolve_round_source_model(root, "dt2"), "release-model:tag")

            release_manifest.write_text(json.dumps({}), encoding="utf-8")
            legacy_manifest = root / "release" / "release_manifest.json"
            legacy_manifest.parent.mkdir()
            legacy_manifest.write_text(
                json.dumps({"ollama_model": "legacy-model:tag"}),
                encoding="utf-8",
            )
            self.assertEqual(resolve_round_source_model(root, "dt2"), "legacy-model:tag")

            legacy_manifest.write_text(json.dumps({"ollama_model": ""}), encoding="utf-8")
            self.assertEqual(resolve_round_source_model(root, "dt2"), "llama3:8b")

    def test_ensure_round_zip_finds_file_or_raises_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source_dir = Path(temp_dir)
            zip_file = source_dir / "dt1.zip"
            zip_file.write_text("fake_zip", encoding="utf-8")

            found = ensure_round_zip("dt1", source_dir)
            self.assertEqual(found, zip_file)

            with self.assertRaises(FileNotFoundError) as ctx:
                ensure_round_zip("dt2", source_dir)
            self.assertIn("dt2", str(ctx.exception))

    def test_extract_txt_from_zip_filters_non_txt_and_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            zip_path = base / "test.zip"
            dest_dir = base / "extracted"

            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "Texto 1")
                zf.writestr("subfolder/000002.txt", "Texto 2")
                zf.writestr("image.png", "binary")
                zf.writestr("empty_dir/", "")

            extracted = extract_txt_from_zip(zip_path, dest_dir)
            extracted_names = [f.name for f in extracted]

            self.assertEqual(extracted_names, ["000001.txt", "000002.txt"])
            self.assertEqual((dest_dir / "000001.txt").read_text(encoding="utf-8"), "Texto 1")
            self.assertEqual((dest_dir / "000002.txt").read_text(encoding="utf-8"), "Texto 2")
            self.assertFalse((dest_dir / "image.png").exists())

    def test_build_ollama_modelfile_and_write(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            snapshot_mf = build_ollama_modelfile("dt1_snapshot", "custom-model")
            self.assertIn("FROM llama3:8b", snapshot_mf)
            self.assertIn("Versão snapshot do ciclo dt1_snapshot", snapshot_mf)
            self.assertIn("PARAMETER temperature 0.1", snapshot_mf)

            release_mf = build_ollama_modelfile("dt32", "custom-model", source_model="base-snapshot")
            self.assertIn("FROM base-snapshot", release_mf)
            self.assertIn("Versão release do ciclo dt32", release_mf)

            target_path = base / "Modelfile.test"
            written = write_modelfile(target_path, "dt1", "custom-model")
            self.assertEqual(written, target_path)
            self.assertTrue(target_path.exists())

    def test_release_and_final_keep_latest_peft_adapter_reference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_model_dir = base / "training_model"
            snapshot = {
                "round": "dt1",
                "snapshot_dir": str(training_model_dir / "snapshots" / "dt1_snapshot"),
                "modelfile": str(training_model_dir / "snapshots" / "dt1_snapshot" / "Modelfile.dt1.snapshot"),
                "training": {
                    "status": "trained",
                    "artifact_type": "peft_adapter",
                    "output_dir": str(
                        training_model_dir / "snapshots" / "dt1_snapshot" / "checkpoint"
                    ),
                    "method": "qlora",
                    "precision": "bf16",
                    "config": {"base_model": "local/base"},
                },
            }

            release = finalize_release(training_model_dir, [snapshot])
            release_manifest = json.loads(Path(release["manifest"]).read_text(encoding="utf-8"))
            final = finalize_final(training_model_dir, release)
            final_manifest = json.loads(Path(final["manifest"]).read_text(encoding="utf-8"))

            expected_adapter = {
                "adapter_dir": snapshot["training"]["output_dir"],
                "base_model": "local/base",
                "method": "qlora",
                "precision": "bf16",
            }
            self.assertEqual(release_manifest["trained_model"], expected_adapter)
            self.assertEqual(final_manifest["trained_model"], expected_adapter)

    def test_train_round_raises_value_error_if_no_txt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            zip_path = base / "empty.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("doc.pdf", "data")

            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            with self.assertRaises(ValueError) as ctx:
                train_round("dt1", zip_path, base / "training_model", db_path)
            self.assertIn("Nenhum arquivo .txt encontrado", str(ctx.exception))

    def test_train_round_and_finalize_release_flow(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            # Cria ZIP de treinamento com arquivos .txt
            zip_path = base / "dt1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "水和木")
                zf.writestr("000002.txt", "这是一个测试")

            # Executa rodada dt1
            round_result = train_round(
                round_name="dt1",
                zip_path=zip_path,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name="test-llama",
            )

            self.assertEqual(round_result["round"], "dt1")
            self.assertEqual(round_result["extracted_files"], 2)

            snapshot_dir = Path(round_result["snapshot_dir"])
            self.assertTrue(snapshot_dir.exists())
            self.assertTrue((snapshot_dir / "dt1_snapshot_manifest.json").exists())
            self.assertTrue((snapshot_dir / "Modelfile.dt1.snapshot").exists())
            self.assertTrue((snapshot_dir / "dt1_dataset.jsonl").exists())
            self.assertTrue((snapshot_dir / "dt1_summary.json").exists())

            # Valida conteúdo do manifesto
            manifest = json.loads((snapshot_dir / "dt1_snapshot_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["round"], "dt1")
            self.assertEqual(manifest["model_name"], "test-llama")

            # Executa finalize_release
            release_result = finalize_release(
                training_model_dir=training_model_dir,
                snapshots=[round_result],
                model_name="test-llama",
            )

            release_dir = Path(release_result["release_dir"])
            self.assertTrue(release_dir.exists())
            self.assertTrue((release_dir / "Modelfile.release").exists())
            self.assertTrue((release_dir / "release_manifest.json").exists())

            release_manifest = json.loads((release_dir / "release_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(release_manifest["model_name"], "test-llama")
            self.assertEqual(release_manifest["rounds"], ["dt1"])

    def test_run_training_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "data_training"
            source_dir.mkdir()
            training_model_dir = base / "training_model"
            training_model_dir.mkdir()
            (training_model_dir / "ia_llama_models.txt").write_text("old_snapshot\n", encoding="utf-8")
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            zip_path = source_dir / "dt2.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "水和木")

            pipeline_result = run_training_pipeline(
                source_dir=source_dir,
                training_model_dir=training_model_dir,
                db_path=db_path,
                rounds=["dt2"],
                model_name="pipeline-test-model",
            )

            self.assertEqual(pipeline_result["rounds_processed"], ["dt2"])
            self.assertEqual(len(pipeline_result["snapshots"]), 1)
            self.assertTrue(Path(pipeline_result["release"]["release_dir"]).exists())
            catalog_lines = (training_model_dir / "ia_llama_models.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(catalog_lines, ["dt2_snapshot", "RELEASE_1", "FINAL"])

    def test_train_round_staging_cleans_duplicates_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            zip_path = base / "dt1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "测试文本")

            round_result = train_round(
                round_name="dt1",
                zip_path=zip_path,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name="test-llama",
            )
            snapshot_dir = Path(round_result["snapshot_dir"])
            work_dir = training_model_dir / "work"

            # Snapshot tem os arquivos
            self.assertTrue((snapshot_dir / "dt1_dataset.jsonl").exists())
            self.assertTrue((snapshot_dir / "dt1_finetuning.jsonl").exists())
            self.assertTrue((snapshot_dir / "dt1_summary.json").exists())

            # Staging (work) não mantém cópias duplicadas
            self.assertFalse((work_dir / "dt1_dataset.jsonl").exists())
            self.assertFalse((work_dir / "dt1_finetuning.jsonl").exists())
            self.assertFalse((work_dir / "dt1").exists())

    def test_train_round_keeps_work_artifacts_when_explicitly_requested(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            zip_path = base / "dt1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "测试文本")

            round_result = train_round(
                round_name="dt1",
                zip_path=zip_path,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name="test-llama",
                keep_work_artifacts=True,
            )
            snapshot_dir = Path(round_result["snapshot_dir"])
            work_dir = training_model_dir / "work"

            self.assertTrue((snapshot_dir / "dt1_dataset.jsonl").exists())
            self.assertTrue((work_dir / "dt1_dataset.jsonl").exists())
            self.assertTrue((work_dir / "dt1_finetuning.jsonl").exists())

    def test_train_round_exports_parquet_when_requested(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            zip_path = base / "dt1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "水和木")

            round_result = train_round(
                round_name="dt1",
                zip_path=zip_path,
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name="test-llama",
                export_parquet=True,
                parquet_compression="snappy",
            )
            snapshot_dir = Path(round_result["snapshot_dir"])
            self.assertTrue((snapshot_dir / "dt1_dataset.parquet").exists())
            self.assertTrue((snapshot_dir / "dt1_finetuning.parquet").exists())
            self.assertIn("dataset_parquet", round_result)
            self.assertIn("finetuning_parquet", round_result)

            manifest = json.loads((snapshot_dir / "dt1_snapshot_manifest.json").read_text(encoding="utf-8"))
            self.assertIn("finetuning_parquet", manifest["artifacts"])

    def test_run_training_pipeline_continues_each_round_from_previous_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "data_training"
            source_dir.mkdir()
            for round_name in ("dt1", "dt2"):
                (source_dir / f"{round_name}.zip").write_bytes(b"mock")
            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            def train_round_result(*, round_name: str, **kwargs: object) -> dict[str, object]:
                snapshot_dir = training_model_dir / "snapshots" / f"{round_name}_snapshot"
                checkpoint_dir = snapshot_dir / "checkpoint"
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                modelfile = snapshot_dir / f"Modelfile.{round_name}.snapshot"
                modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")
                return {
                    "round": round_name,
                    "snapshot_dir": str(snapshot_dir),
                    "modelfile": str(modelfile),
                    "training": {
                        "status": "trained",
                        "artifact_type": "peft_adapter",
                        "output_dir": str(checkpoint_dir),
                        "method": "lora",
                        "precision": "fp32",
                        "config": {"base_model": "local/model"},
                    },
                }

            with patch(
                "src.app_ia.pipeline.runner.train_round",
                side_effect=train_round_result,
            ) as mocked_train_round:
                run_training_pipeline(
                    source_dir=source_dir,
                    training_model_dir=training_model_dir,
                    db_path=db_path,
                    rounds=["dt1", "dt2"],
                    train_model=True,
                    fine_tuning_config=FineTuningConfig(base_model="local/model"),
                )

            self.assertIsNone(mocked_train_round.call_args_list[0].kwargs["initial_adapter_dir"])
            self.assertEqual(
                mocked_train_round.call_args_list[1].kwargs["initial_adapter_dir"],
                training_model_dir / "snapshots" / "dt1_snapshot" / "checkpoint",
            )

    def test_catalog_registers_incremental_parquet_snapshots_and_releases(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "data_training"
            source_dir.mkdir()
            zip_path = source_dir / "dt1.zip"
            with zipfile.ZipFile(zip_path, "w") as zf:
                zf.writestr("000001.txt", "水和木")

            parquet_dir = base / "parquet"
            parquet_dir.mkdir()
            parquet_path = parquet_dir / "corpus.parquet"
            pq.write_table(pa.Table.from_pydict({"text": ["水木清华"]}), parquet_path)

            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            run_training_pipeline(
                source_dir=source_dir,
                training_model_dir=training_model_dir,
                db_path=db_path,
                rounds=["dt1"],
                model_name="pipeline-parquet-test-model",
                parquet_dir=parquet_dir,
            )

            catalog_lines = (training_model_dir / "ia_llama_models.txt").read_text(encoding="utf-8").splitlines()
            self.assertEqual(
                catalog_lines,
                ["dt1_snapshot", "RELEASE_1", "parquet_01_snapshot", "RELEASE_2", "FINAL"],
            )

    def test_pipeline_processes_all_new_round_sizes_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "raw"
            source_dir.mkdir()
            for index in range(sum(DATASET_SIZES.values())):
                (source_dir / f"doc_{index:04d}.txt").write_text("水木", encoding="utf-8")

            training_source = base / "data_training"
            organize_training_data(source_dir, training_source)
            training_model_dir = base / "training_model"
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            result = run_training_pipeline(
                source_dir=training_source,
                training_model_dir=training_model_dir,
                db_path=db_path,
                parquet_dir=base / "no_parquet",
            )

            self.assertEqual(result["rounds_processed"], list(DATASET_SIZES))
            self.assertEqual(
                [snapshot["extracted_files"] for snapshot in result["snapshots"]],
                list(DATASET_SIZES.values()),
            )
            self.assertEqual(
                [snapshot["metadata"]["files_processed"] for snapshot in result["snapshots"]],
                list(DATASET_SIZES.values()),
            )
            self.assertEqual(
                result["releases"][0]["snapshots_used"],
                list(DATASET_SIZES),
            )
            self.assertTrue((training_model_dir / "releases" / "RELEASE_1").is_dir())
            self.assertTrue((training_model_dir / "final" / "FINAL").is_dir())

    def test_pipeline_publishes_all_rounds_and_parquet_releases_as_distinct_ollama_models(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "data_training"
            source_dir.mkdir()
            round_names = ("dt1", "dt2", "dt3", "dt4", "dt5")
            for round_name in round_names:
                (source_dir / f"{round_name}.zip").touch()
            parquet_dir = base / "parquet"
            parquet_dir.mkdir()
            for filename in ("corpus_01.parquet", "corpus_02.parquet"):
                (parquet_dir / filename).touch()
            training_model_dir = base / "training_model"

            def train_round_result(*, round_name: str, **kwargs: object) -> dict[str, object]:
                snapshot_dir = training_model_dir / "snapshots" / f"{round_name}_snapshot"
                snapshot_dir.mkdir(parents=True, exist_ok=True)
                adapter_dir = snapshot_dir / "checkpoint"
                adapter_dir.mkdir()
                modelfile = snapshot_dir / f"Modelfile.{round_name}.snapshot"
                modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")
                manifest = snapshot_dir / f"{round_name}_snapshot_manifest.json"
                manifest.write_text("{}", encoding="utf-8")
                training = {
                    "status": "trained",
                    "artifact_type": "peft_adapter",
                    "output_dir": str(adapter_dir),
                    "method": "lora",
                    "precision": "fp32",
                    "config": {"base_model": "local/model"},
                }
                return {
                    "round": round_name,
                    "snapshot_dir": str(snapshot_dir),
                    "modelfile": str(modelfile),
                    "manifest": str(manifest),
                    "metadata": {"base_model": "llama3:8b"},
                    "training": training,
                }

            with (
                patch("src.app_ia.pipeline.runner.ensure_ollama_available"),
                patch(
                    "src.app_ia.pipeline.runner.publish_trained_adapter_to_ollama",
                    side_effect=lambda trained_model, tag, model_name, timeout: tag,
                ) as publish_snapshot,
                patch(
                    "src.app_ia.pipeline.runner.copy_ollama_model",
                    side_effect=lambda source, target, timeout: target,
                ) as copy_model,
                patch(
                    "src.app_ia.pipeline.runner.train_round",
                    side_effect=train_round_result,
                ),
            ):
                result = run_training_pipeline(
                    source_dir=source_dir,
                    training_model_dir=training_model_dir,
                    db_path=base / "swpc.sqlite",
                    rounds=list(round_names),
                    model_name="pipeline-test-model",
                    train_model=True,
                    fine_tuning_config=FineTuningConfig(base_model="local/model"),
                    parquet_dir=parquet_dir,
                    publish_ollama=True,
                )

            self.assertEqual(
                [snapshot["round"] for snapshot in result["snapshots"]],
                [*round_names, "parquet_01", "parquet_02"],
            )
            self.assertEqual(publish_snapshot.call_count, 7)
            self.assertEqual(
                [call.args[1] for call in copy_model.call_args_list],
                [
                    "pipeline-test-model:release_1",
                    "pipeline-test-model:release_2",
                    "pipeline-test-model:release_3",
                    "pipeline-test-model:final",
                ],
            )
            self.assertEqual(
                (training_model_dir / "ia_llama_models.txt").read_text(encoding="utf-8").splitlines(),
                [
                    "dt1_snapshot",
                    "dt2_snapshot",
                    "dt3_snapshot",
                    "dt4_snapshot",
                    "dt5_snapshot",
                    "RELEASE_1",
                    "parquet_01_snapshot",
                    "RELEASE_2",
                    "parquet_02_snapshot",
                    "RELEASE_3",
                    "FINAL",
                ],
            )
            release_1 = training_model_dir / "releases" / "RELEASE_1"
            self.assertEqual(
                json.loads((release_1 / "RELEASE_1_manifest.json").read_text(encoding="utf-8"))["rounds"],
                list(round_names),
            )
            self.assertIn("FROM pipeline-test-model:dt5", (release_1 / "Modelfile.RELEASE_1").read_text())
            final_manifest = training_model_dir / "final" / "FINAL" / "FINAL_manifest.json"
            self.assertEqual(
                json.loads(final_manifest.read_text(encoding="utf-8"))["ollama_model"],
                "pipeline-test-model:final",
            )
            self.assertEqual(ollama_model_tag("Pipeline Test Model", "RELEASE_1"), "pipeline-test-model:release_1")

    def test_publish_trained_adapter_merges_and_imports_safetensors_into_ollama(self) -> None:
        torch = SimpleNamespace(
            float32="fp32-dtype",
            float16="fp16-dtype",
            bfloat16="bf16-dtype",
            cuda=SimpleNamespace(is_available=Mock(return_value=False)),
        )
        base_model = Mock()
        adapted_model = Mock()
        merged_model = Mock()
        adapted_model.merge_and_unload.return_value = merged_model
        transformers = SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=base_model)),
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=Mock())),
        )
        peft = SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock(return_value=adapted_model)))
        completed = subprocess.CompletedProcess(
            args=["ollama", "create"],
            returncode=0,
            stdout="success",
            stderr="",
        )
        with (
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers, "peft": peft}),
            patch("src.app_ia.pipeline.publishing.subprocess.run", return_value=completed) as run,
        ):
            published_tag = publish_trained_adapter_to_ollama(
                {
                    "adapter_dir": "/tmp/adapter",
                    "base_model": "local/model",
                    "precision": "fp32",
                },
                "model:dt1",
                "model",
            )

        self.assertEqual(published_tag, "model:dt1")
        transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            "local/model",
            torch_dtype="fp32-dtype",
        )
        adapted_model.merge_and_unload.assert_called_once_with()
        merged_model.save_pretrained.assert_called_once()
        self.assertTrue(merged_model.save_pretrained.call_args.kwargs["safe_serialization"])
        self.assertEqual(run.call_args.args[0][:4], ["ollama", "create", "model:dt1", "--experimental"])

    def test_ensure_ollama_available_checks_executable_and_supported_create_option(self) -> None:
        with patch("src.app_ia.pipeline.publishing.shutil.which", return_value=None):
            with self.assertRaisesRegex(FileNotFoundError, "não foi encontrado"):
                ensure_ollama_available()

        with (
            patch("src.app_ia.pipeline.publishing.shutil.which", return_value="/usr/bin/ollama"),
            patch(
                "src.app_ia.pipeline.publishing.subprocess.run",
                side_effect=subprocess.TimeoutExpired("ollama list", 1),
            ),
        ):
            with self.assertRaisesRegex(TimeoutError, "não respondeu"):
                ensure_ollama_available(timeout=1)

        unavailable = subprocess.CompletedProcess(
            args=["ollama", "list"], returncode=1, stdout="", stderr="server unavailable"
        )
        with (
            patch("src.app_ia.pipeline.publishing.shutil.which", return_value="/usr/bin/ollama"),
            patch("src.app_ia.pipeline.publishing.subprocess.run", return_value=unavailable),
        ):
            with self.assertRaisesRegex(RuntimeError, "server unavailable"):
                ensure_ollama_available()

        available = subprocess.CompletedProcess(args=["ollama"], returncode=0, stdout="", stderr="")
        with (
            patch("src.app_ia.pipeline.publishing.shutil.which", return_value="/usr/bin/ollama"),
            patch(
                "src.app_ia.pipeline.publishing.subprocess.run",
                side_effect=[
                    available,
                    subprocess.TimeoutExpired("ollama create --help", 1),
                ],
            ),
        ):
            with self.assertRaisesRegex(TimeoutError, "comando de criação"):
                ensure_ollama_available(timeout=1)

        unsupported_options = (
            subprocess.CompletedProcess(args=["ollama"], returncode=1, stdout="", stderr=""),
            subprocess.CompletedProcess(args=["ollama"], returncode=0, stdout="usage", stderr=""),
        )
        for help_result in unsupported_options:
            with (
                self.subTest(help_result=help_result.returncode, stdout=help_result.stdout),
                patch("src.app_ia.pipeline.publishing.shutil.which", return_value="/usr/bin/ollama"),
                patch(
                    "src.app_ia.pipeline.publishing.subprocess.run",
                    side_effect=[available, help_result],
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "opção --experimental"):
                    ensure_ollama_available()

        supported = subprocess.CompletedProcess(
            args=["ollama"], returncode=0, stdout="--experimental", stderr=""
        )
        with (
            patch("src.app_ia.pipeline.publishing.shutil.which", return_value="/usr/bin/ollama"),
            patch(
                "src.app_ia.pipeline.publishing.subprocess.run",
                side_effect=[available, supported],
            ) as run,
        ):
            ensure_ollama_available(timeout=5)

        self.assertEqual(run.call_count, 2)
        self.assertEqual(run.call_args.kwargs["timeout"], 5)

    def test_publish_trained_adapter_validates_metadata_and_precision(self) -> None:
        for metadata in (
            {},
            {"adapter_dir": "/tmp/adapter"},
            {"adapter_dir": "/tmp/adapter", "base_model": "local/model"},
        ):
            with self.subTest(metadata=metadata), self.assertRaisesRegex(ValueError, "incompletos"):
                publish_trained_adapter_to_ollama(metadata, "model:dt1", "model")

        torch = SimpleNamespace(
            float32="fp32-dtype",
            float16="fp16-dtype",
            bfloat16="bf16-dtype",
            cuda=SimpleNamespace(is_available=Mock(return_value=False)),
        )
        transformers = SimpleNamespace(AutoModelForCausalLM=None, AutoTokenizer=None)
        peft = SimpleNamespace(PeftModel=None)
        with (
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers, "peft": peft}),
            self.assertRaisesRegex(ValueError, "Precisão não suportada"),
        ):
            publish_trained_adapter_to_ollama(
                {"adapter_dir": "/tmp/adapter", "base_model": "local/model", "precision": "int8"},
                "model:dt1",
                "model",
            )

    def test_publish_trained_adapter_surfaces_ollama_failures(self) -> None:
        torch = SimpleNamespace(
            float32="fp32-dtype",
            float16="fp16-dtype",
            bfloat16="bf16-dtype",
            cuda=SimpleNamespace(is_available=Mock(return_value=True)),
        )
        base_model = Mock()
        adapted_model = Mock()
        merged_model = Mock()
        adapted_model.merge_and_unload.return_value = merged_model
        transformers = SimpleNamespace(
            AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=base_model)),
            AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=Mock())),
        )
        peft = SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=Mock(return_value=adapted_model)))
        adapter = {"adapter_dir": "/tmp/adapter", "base_model": "local/model", "precision": "bf16"}

        with (
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers, "peft": peft}),
            patch(
                "src.app_ia.pipeline.publishing.subprocess.run",
                side_effect=subprocess.TimeoutExpired("ollama create", 1),
            ),
        ):
            with self.assertRaisesRegex(TimeoutError, "Tempo limite"):
                publish_trained_adapter_to_ollama(adapter, "model:dt1", "model", timeout=1)

        failed = subprocess.CompletedProcess(
            args=["ollama", "create"], returncode=1, stdout="", stderr="create failed"
        )
        with (
            patch.dict("sys.modules", {"torch": torch, "transformers": transformers, "peft": peft}),
            patch("src.app_ia.pipeline.publishing.subprocess.run", return_value=failed),
        ):
            with self.assertRaisesRegex(RuntimeError, "create failed"):
                publish_trained_adapter_to_ollama(adapter, "model:dt1", "model")

        transformers.AutoModelForCausalLM.from_pretrained.assert_called_with(
            "local/model",
            torch_dtype="bf16-dtype",
            device_map="auto",
        )

    def test_copy_ollama_model_reports_timeout_and_failure(self) -> None:
        with patch(
            "src.app_ia.pipeline.publishing.subprocess.run",
            side_effect=subprocess.TimeoutExpired("ollama cp", 1),
        ):
            with self.assertRaisesRegex(TimeoutError, "Tempo limite"):
                copy_ollama_model("source:tag", "target:tag", timeout=1)

        failed = subprocess.CompletedProcess(
            args=["ollama", "cp"], returncode=1, stdout="", stderr="copy failed"
        )
        with patch("src.app_ia.pipeline.publishing.subprocess.run", return_value=failed):
            with self.assertRaisesRegex(RuntimeError, "copy failed"):
                copy_ollama_model("source:tag", "target:tag")

        succeeded = subprocess.CompletedProcess(
            args=["ollama", "cp"], returncode=0, stdout="", stderr=""
        )
        with patch("src.app_ia.pipeline.publishing.subprocess.run", return_value=succeeded):
            self.assertEqual(copy_ollama_model("source:tag", "target:tag"), "target:tag")

    def test_parse_args(self) -> None:
        with patch("sys.argv", ["script.py", "--model-name", "custom-swpc", "--rounds", "dt1", "dt2"]):
            args = parse_args()
            self.assertEqual(args.model_name, "custom-swpc")
            self.assertEqual(args.rounds, ["dt1", "dt2"])

    def test_parse_args_supports_ollama_publication(self) -> None:
        with patch(
            "sys.argv",
            ["script.py", "--train-model", "--publish-ollama", "--ollama-timeout", "900"],
        ):
            args = parse_args()

        self.assertTrue(args.train_model)
        self.assertTrue(args.publish_ollama)
        self.assertEqual(args.ollama_timeout, 900)

    def test_parse_args_supports_real_training_configuration(self) -> None:
        with patch(
            "sys.argv",
            [
                "script.py",
                "--train-model",
                "--base-model",
                "local/model",
                "--epochs",
                "2",
                "--finetuning-method",
                "qlora",
                "--lora-rank",
                "16",
                "--training-precision",
                "bf16",
            ],
        ):
            args = parse_args()
            self.assertTrue(args.train_model)
            self.assertEqual(args.base_model, "local/model")
            self.assertEqual(args.epochs, 2.0)
            self.assertEqual(args.finetuning_method, "qlora")
            self.assertEqual(args.lora_rank, 16)
            self.assertEqual(args.training_precision, "bf16")

    def test_fine_tuning_config_is_reproducible(self) -> None:
        config = FineTuningConfig(
            base_model="local/model",
            epochs=2.0,
            max_length=512,
            method="qlora",
            lora_rank=16,
        )
        self.assertEqual(config.base_model, "local/model")
        self.assertEqual(config.max_length, 512)
        self.assertEqual(config.method, "qlora")
        self.assertEqual(config.lora_rank, 16)

    def test_fine_tuning_config_rejects_invalid_lora_values(self) -> None:
        with self.assertRaisesRegex(ValueError, "method"):
            FineTuningConfig(method="full")
        with self.assertRaisesRegex(ValueError, "lora_rank"):
            FineTuningConfig(lora_rank=0)
        with self.assertRaisesRegex(ValueError, "lora_dropout"):
            FineTuningConfig(lora_dropout=1)

    def test_fine_tuning_config_rejects_invalid_ranges(self) -> None:
        invalid_configs = (
            {"precision": "int8"},
            {"eval_split_ratio": 0},
            {"epochs": 0},
            {"max_length": 0},
            {"logging_steps": 0},
            {"lora_alpha": 0},
            {"lora_target_modules": ()},
        )
        for values in invalid_configs:
            with self.subTest(values=values), self.assertRaises(ValueError):
                FineTuningConfig(**values)

    def test_qlora_fails_clearly_without_cuda(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path = Path(temp_dir) / "dataset.jsonl"
            dataset_path.write_text('{"text":"sample"}\n', encoding="utf-8")
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=Mock(return_value=False)),
                float32="float32",
                float16="float16",
                bfloat16="bfloat16",
            )
            dependencies = {
                "torch": torch,
                "datasets": SimpleNamespace(load_dataset=Mock()),
                "transformers": SimpleNamespace(
                    AutoModelForCausalLM=Mock(),
                    AutoTokenizer=Mock(),
                    BitsAndBytesConfig=Mock(),
                    DataCollatorForLanguageModeling=Mock(),
                    Trainer=Mock(),
                    TrainingArguments=Mock(),
                ),
            }
            with patch.dict("sys.modules", dependencies):
                with self.assertRaisesRegex(RuntimeError, "QLoRA requer uma GPU CUDA"):
                    FineTuningEngine(FineTuningConfig(method="qlora")).train(
                        dataset_path,
                        Path(temp_dir) / "output",
                    )

    def test_lora_training_saves_adapter_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            dataset_path = base / "dataset.jsonl"
            dataset_path.write_text('{"text":"sample"}\n', encoding="utf-8")

            tokenizer = Mock(pad_token=None, eos_token="eos", pad_token_id=0)
            tokenizer.return_value = {"input_ids": [[1, 2]]}
            dataset = MagicMock()
            dataset.map.return_value = dataset
            dataset.column_names = ["text"]
            dataset.__len__.return_value = 10
            train_dataset = MagicMock()
            train_dataset.__len__.return_value = 9
            eval_dataset = MagicMock()
            eval_dataset.__len__.return_value = 1
            dataset.train_test_split.return_value = {"train": train_dataset, "test": eval_dataset}
            model = Mock(config=SimpleNamespace(pad_token_id=None, use_cache=True))
            trainer = Mock()
            trainer.train.return_value.metrics = {"train_loss": 0.25}
            trainer.evaluate.return_value = {"eval_loss": 0.5}

            lora_config = Mock()
            get_peft_model = Mock(return_value=model)
            transformers = SimpleNamespace(
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)),
                AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
                BitsAndBytesConfig=Mock(),
                DataCollatorForLanguageModeling=Mock(return_value=object()),
                Trainer=Mock(return_value=trainer),
                TrainingArguments=Mock(return_value=object()),
            )
            peft = SimpleNamespace(
                LoraConfig=lora_config,
                PeftConfig=SimpleNamespace(
                    from_pretrained=Mock(
                        return_value=SimpleNamespace(base_model_name_or_path="local/model")
                    )
                ),
                PeftModel=SimpleNamespace(from_pretrained=Mock(return_value=model)),
                TaskType=SimpleNamespace(CAUSAL_LM="CAUSAL_LM"),
                get_peft_model=get_peft_model,
            )
            datasets = SimpleNamespace(load_dataset=Mock(return_value=dataset))
            torch = SimpleNamespace(
                cuda=SimpleNamespace(is_available=Mock(return_value=False)),
                float32="float32",
                float16="float16",
                bfloat16="bfloat16",
            )

            with (
                patch.dict(
                    "sys.modules",
                    {
                        "torch": torch,
                        "transformers": transformers,
                        "peft": peft,
                        "datasets": datasets,
                    },
                ),
            ):
                result = FineTuningEngine(FineTuningConfig(base_model="local/model")).train(
                    dataset_path,
                    base / "output",
                )

            self.assertEqual(result["method"], "lora")
            self.assertEqual(result["artifact_type"], "peft_adapter")
            self.assertEqual(result["training_examples"], 9)
            self.assertEqual(result["validation_examples"], 1)
            self.assertEqual(result["metrics"]["eval_loss"], 0.5)
            self.assertAlmostEqual(result["metrics"]["eval_perplexity"], 1.6487, places=3)
            manifest = json.loads((base / "output" / "training_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["precision"], "fp32")
            self.assertEqual(manifest["validation_examples"], 1)
            lora_config.assert_called_once()
            self.assertEqual(lora_config.call_args.kwargs["r"], 8)
            get_peft_model.assert_called_once_with(model, lora_config.return_value)
            transformers.Trainer.assert_called_once()
            self.assertEqual(transformers.Trainer.call_args.kwargs["train_dataset"], train_dataset)
            self.assertEqual(transformers.Trainer.call_args.kwargs["eval_dataset"], eval_dataset)

            with patch.dict(
                "sys.modules",
                {
                    "torch": torch,
                    "transformers": transformers,
                    "peft": peft,
                    "datasets": datasets,
                },
            ):
                next_result = FineTuningEngine(FineTuningConfig(base_model="local/model")).train(
                    dataset_path,
                    base / "next_output",
                    initial_adapter_dir=base / "output",
                )
            self.assertEqual(next_result["initial_adapter_dir"], str(base / "output"))
            peft.PeftConfig.from_pretrained.assert_called_once_with(base / "output")
            peft.PeftModel.from_pretrained.assert_called_once_with(
                model,
                base / "output",
                is_trainable=True,
            )
            get_peft_model.assert_called_once()

    def test_qlora_training_formats_examples_and_reports_overflowing_perplexity(self) -> None:
        class FakeDataset:
            def __init__(self, rows: list[dict[str, object]]) -> None:
                self.rows = rows
                self.column_names = list(rows[0]) if rows else []

            def __len__(self) -> int:
                return len(self.rows)

            def map(self, function, batched: bool = False, **kwargs):
                if batched:
                    batch = {"text": [str(row["text"]) for row in self.rows]}
                    mapped = function(batch)
                    return FakeDataset(
                        [{key: values[index] for key, values in mapped.items()} for index in range(len(self.rows))]
                    )
                return FakeDataset([function(row) for row in self.rows])

            def train_test_split(self, **kwargs):
                return {
                    "train": FakeDataset(self.rows[:1]),
                    "test": FakeDataset(self.rows[1:]),
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            dataset_path = base / "dataset.parquet"
            dataset_path.touch()
            raw_dataset = FakeDataset(
                [
                    {"messages": [{"role": "user", "content": "你好"}]},
                    {"text": "世界"},
                ]
            )
            tokenizer = Mock(pad_token=None, eos_token="eos", pad_token_id=0, chat_template=None)
            tokenizer.side_effect = lambda texts, **kwargs: {"input_ids": [[1] for _ in texts]}
            model = Mock(config=SimpleNamespace(pad_token_id=None, use_cache=True))
            trainer = Mock()
            trainer.train.return_value.metrics = {"train_loss": 0.25}
            trainer.evaluate.return_value = {"eval_loss": 1000.0}
            datasets = SimpleNamespace(load_dataset=Mock(return_value=raw_dataset))
            transformers = SimpleNamespace(
                AutoModelForCausalLM=SimpleNamespace(from_pretrained=Mock(return_value=model)),
                AutoTokenizer=SimpleNamespace(from_pretrained=Mock(return_value=tokenizer)),
                BitsAndBytesConfig=Mock(return_value="quantization"),
                DataCollatorForLanguageModeling=Mock(return_value="collator"),
                Trainer=Mock(return_value=trainer),
                TrainingArguments=Mock(return_value="arguments"),
            )
            peft = SimpleNamespace(
                LoraConfig=Mock(),
                PeftConfig=Mock(),
                PeftModel=Mock(),
                TaskType=SimpleNamespace(CAUSAL_LM="CAUSAL_LM"),
                get_peft_model=Mock(return_value=model),
                prepare_model_for_kbit_training=Mock(return_value=model),
            )
            torch = SimpleNamespace(
                cuda=SimpleNamespace(
                    is_available=Mock(return_value=True),
                    is_bf16_supported=Mock(return_value=True),
                ),
                float32="float32",
                float16="float16",
                bfloat16="bfloat16",
            )

            with patch.dict(
                "sys.modules",
                {
                    "torch": torch,
                    "transformers": transformers,
                    "peft": peft,
                    "datasets": datasets,
                    "bitsandbytes": ModuleType("bitsandbytes"),
                },
            ):
                result = FineTuningEngine(
                    FineTuningConfig(method="qlora", base_model="local/model")
                ).train(dataset_path, base / "output")

            self.assertEqual(result["precision"], "bf16")
            self.assertEqual(result["training_examples"], 1)
            self.assertEqual(result["validation_examples"], 1)
            self.assertIsNone(result["metrics"]["eval_perplexity"])
            datasets.load_dataset.assert_called_once_with(
                "parquet",
                data_files=str(dataset_path),
                split="train",
            )
            peft.prepare_model_for_kbit_training.assert_called_once_with(
                model,
                use_gradient_checkpointing=True,
            )
            tokenizer.assert_called_once_with(
                ["user: 你好", "世界"],
                truncation=True,
                max_length=1024,
                padding=False,
            )
            transformers.Trainer.assert_called_once()

    def test_training_reports_missing_dependencies_dataset_and_precision_errors(self) -> None:
        torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=Mock(return_value=False),
                is_bf16_supported=Mock(return_value=False),
            ),
            float32="float32",
            float16="float16",
            bfloat16="bfloat16",
        )
        transformers = SimpleNamespace(
            AutoModelForCausalLM=Mock(),
            AutoTokenizer=Mock(),
            BitsAndBytesConfig=Mock(),
            DataCollatorForLanguageModeling=Mock(),
            Trainer=Mock(),
            TrainingArguments=Mock(),
        )
        peft = SimpleNamespace(
            LoraConfig=Mock(),
            PeftConfig=Mock(),
            PeftModel=Mock(),
            TaskType=SimpleNamespace(CAUSAL_LM="CAUSAL_LM"),
            get_peft_model=Mock(),
        )
        dependencies = {
            "torch": torch,
            "datasets": SimpleNamespace(load_dataset=Mock()),
            "transformers": transformers,
            "peft": peft,
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            dataset_path = base / "dataset.jsonl"
            dataset_path.write_text('{"text":"sample"}\n', encoding="utf-8")

            with patch.dict("sys.modules", {**dependencies, "datasets": None}):
                with self.assertRaisesRegex(RuntimeError, "transformers e datasets instalados"):
                    FineTuningEngine().train(dataset_path, base / "output")

            with patch.dict("sys.modules", dependencies):
                with self.assertRaisesRegex(FileNotFoundError, "nao encontrado"):
                    FineTuningEngine().train(base / "missing.jsonl", base / "output")
                with self.assertRaisesRegex(RuntimeError, "precisao fp16 requer"):
                    FineTuningEngine(FineTuningConfig(precision="fp16")).train(
                        dataset_path,
                        base / "output",
                    )
                with self.assertRaisesRegex(RuntimeError, "precisao bf16 requer"):
                    FineTuningEngine(FineTuningConfig(precision="bf16")).train(
                        dataset_path,
                        base / "output",
                    )

                empty_dataset = MagicMock()
                empty_dataset.__len__.return_value = 0
                dependencies["datasets"].load_dataset.return_value = empty_dataset
                with self.assertRaisesRegex(ValueError, "não contém exemplos"):
                    FineTuningEngine().train(dataset_path, base / "output")

    def test_training_weights_calculate_batch_warmup_and_learning_rate(self) -> None:
        weights = TrainingWeights(
            learning_rate=1.0,
            batch_size=2,
            gradient_accumulation_steps=4,
            warmup_ratio=0.2,
        )
        self.assertEqual(weights.effective_batch_size, 8)
        self.assertEqual(weights.warmup_steps(10), 2)
        self.assertEqual(weights.learning_rate_at(1, 10), 0.5)
        self.assertEqual(weights.learning_rate_at(2, 10), 1.0)
        self.assertEqual(weights.learning_rate_at(10, 10), 0.0)

    def test_training_weights_reject_invalid_values(self) -> None:
        with self.assertRaises(ValueError):
            TrainingWeights(learning_rate=0)
        with self.assertRaises(ValueError):
            TrainingWeights(warmup_ratio=1)

    def test_train_round_and_pipeline_with_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            db_path = base / "swpc.sqlite"
            create_mock_swpc_db(db_path)

            parquet_file = base / "corpus.parquet"
            table = pa.Table.from_pydict({"text": ["水木清华", "山川壮丽"]})
            pq.write_table(table, str(parquet_file))

            training_model_dir = base / "training_model"

            # Executa uma rodada usando Parquet
            round_result = train_round(
                round_name="dt1",
                training_model_dir=training_model_dir,
                db_path=db_path,
                model_name="parquet-llama",
                parquet_source=parquet_file,
            )

            self.assertEqual(round_result["round"], "dt1")
            self.assertEqual(round_result["source_type"], "parquet")
            self.assertEqual(round_result["extracted_files"], 2)
            self.assertTrue(Path(round_result["snapshot_dir"]).exists())
            self.assertTrue(Path(round_result["dataset_jsonl"]).exists())

            # Executa pipeline completo com Parquet
            pipeline_result = run_training_pipeline(
                training_model_dir=training_model_dir,
                db_path=db_path,
                rounds=["dt1"],
                model_name="parquet-pipeline-model",
                source_parquet=parquet_file,
            )

            self.assertEqual(pipeline_result["rounds_processed"], ["dt1"])
            self.assertEqual(pipeline_result["source_parquet"], str(parquet_file))
            self.assertEqual(len(pipeline_result["snapshots"]), 1)
            self.assertTrue(Path(pipeline_result["release"]["release_dir"]).exists())

    def test_parse_args_with_parquet(self) -> None:
        with patch("sys.argv", ["script.py", "--source-parquet", "assets/dataset/corpus_20.parquet", "--parquet-text-column", "text"]):
            args = parse_args()
            self.assertEqual(str(args.source_parquet), "assets/dataset/corpus_20.parquet")
            self.assertEqual(args.parquet_text_column, "text")


if __name__ == "__main__":
    unittest.main()
