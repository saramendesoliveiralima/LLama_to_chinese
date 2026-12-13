from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.app_legados import app_training_dataset


class LegacyTrainingDatasetCliTest(unittest.TestCase):
    def _mock_exports(self):
        return (
            patch.object(app_training_dataset, "prepare_training_workspace"),
            patch.object(app_training_dataset, "build_training_dataset"),
            patch.object(app_training_dataset, "build_training_dataset_from_parquet"),
            patch.object(app_training_dataset, "convert_jsonl_to_finetuning_dataset"),
            patch.object(app_training_dataset, "save_model_artifacts"),
        )

    def test_main_builds_dataset_from_text_files_and_prints_export_summary(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "model"
            result = {
                "aggregate_summary": {"files_processed": 3},
                "dataset_records": 4,
                "output_jsonl": str(model_dir / "dataset.jsonl"),
                "output_summary": str(model_dir / "summary.json"),
            }
            finetuning = {
                "output_finetuning": str(model_dir / "finetuning.jsonl"),
                "records_generated": 4,
            }
            artifacts = {
                "checkpoint_dir": str(model_dir / "checkpoint"),
                "gguf_path": str(model_dir / "model.gguf"),
            }
            stdout = io.StringIO()
            (
                prepare_workspace,
                build_dataset,
                build_parquet,
                convert,
                save_artifacts,
            ) = self._mock_exports()
            with (
                prepare_workspace as prepared,
                build_dataset as build,
                build_parquet as build_from_parquet,
                convert as convert_dataset,
                save_artifacts as save,
                redirect_stdout(stdout),
            ):
                build.return_value = result
                convert_dataset.return_value = finetuning
                save.return_value = artifacts
                app_training_dataset.main(
                    [
                        "--training-dir",
                        "training",
                        "--db-path",
                        "mapping.sqlite",
                        "--training-model-dir",
                        str(model_dir),
                        "--max-files",
                        "3",
                        "--model-name",
                        "test-model",
                    ]
                )

            prepared.assert_called_once_with(model_dir)
            build.assert_called_once()
            self.assertEqual(build.call_args.kwargs["training_dir"], Path("training"))
            self.assertEqual(build.call_args.kwargs["db_path"], Path("mapping.sqlite"))
            self.assertEqual(build.call_args.kwargs["max_files"], 3)
            self.assertEqual(
                build.call_args.kwargs["output_jsonl"],
                model_dir / app_training_dataset.DEFAULT_OUTPUT_JSONL.name,
            )
            build_from_parquet.assert_not_called()
            convert_dataset.assert_called_once_with(
                input_jsonl=model_dir / app_training_dataset.DEFAULT_OUTPUT_JSONL.name,
                output_finetuning_path=model_dir / app_training_dataset.DEFAULT_OUTPUT_FINETUNING.name,
            )
            save.assert_called_once_with(
                model=None,
                tokenizer=None,
                checkpoint_dir=model_dir / app_training_dataset.DEFAULT_CHECKPOINT_DIR.name,
                gguf_path=model_dir / "model.gguf",
                model_name="test-model",
            )
            self.assertIn("Arquivos processados: 3", stdout.getvalue())
            self.assertIn("Registros de fine-tuning: 4", stdout.getvalue())

    def test_main_builds_dataset_from_parquet_and_preserves_absolute_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_dir = base_dir / "model"
            output_jsonl = base_dir / "external" / "dataset.jsonl"
            output_summary = base_dir / "external" / "summary.json"
            output_finetuning = base_dir / "external" / "finetuning.jsonl"
            checkpoint_dir = base_dir / "external" / "checkpoint"
            gguf_path = base_dir / "external" / "model.gguf"
            (
                prepare_workspace,
                build_dataset,
                build_parquet,
                convert,
                save_artifacts,
            ) = self._mock_exports()
            with (
                prepare_workspace as prepared,
                build_dataset as build,
                build_parquet as build_from_parquet,
                convert as convert_dataset,
                save_artifacts as save,
                redirect_stdout(io.StringIO()),
            ):
                build_from_parquet.return_value = {
                    "aggregate_summary": {"files_processed": 1},
                    "dataset_records": 1,
                    "output_jsonl": str(output_jsonl),
                    "output_summary": str(output_summary),
                }
                convert_dataset.return_value = {
                    "output_finetuning": str(output_finetuning),
                    "records_generated": 1,
                }
                save.return_value = {
                    "checkpoint_dir": str(checkpoint_dir),
                    "gguf_path": str(gguf_path),
                }
                app_training_dataset.main(
                    [
                        "--source-parquet",
                        "corpus.parquet",
                        "--parquet-text-column",
                        "content",
                        "--output-jsonl",
                        str(output_jsonl),
                        "--output-summary",
                        str(output_summary),
                        "--output-finetuning",
                        str(output_finetuning),
                        "--training-model-dir",
                        str(model_dir),
                        "--checkpoint-dir",
                        str(checkpoint_dir),
                        "--gguf-path",
                        str(gguf_path),
                    ]
                )

            build.assert_not_called()
            build_from_parquet.assert_called_once_with(
                parquet_source=Path("corpus.parquet"),
                db_path=app_training_dataset.DEFAULT_DB_PATH,
                output_jsonl=output_jsonl,
                output_summary=output_summary,
                max_records=None,
                text_column="content",
            )
            convert_dataset.assert_called_once_with(
                input_jsonl=output_jsonl,
                output_finetuning_path=output_finetuning,
            )
            save.assert_called_once_with(
                model=None,
                tokenizer=None,
                checkpoint_dir=checkpoint_dir,
                gguf_path=gguf_path,
                model_name="swpc-llama",
            )
            prepared.assert_called_once_with(model_dir)


if __name__ == "__main__":
    unittest.main()
