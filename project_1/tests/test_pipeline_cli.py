from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from src.app_ia.pipeline.cli import main, parse_args


class PipelineCliTest(unittest.TestCase):
    def test_parse_args_defaults_to_three_training_rounds(self) -> None:
        with patch("sys.argv", ["pipeline"]):
            args = parse_args()

        self.assertEqual(args.rounds, ["dt1", "dt2", "dt3"])

    def test_main_rejects_publication_without_training(self) -> None:
        with (
            patch.object(sys, "argv", ["pipeline", "--publish-ollama"]),
            self.assertRaisesRegex(SystemExit, "--publish-ollama requer --train-model"),
        ):
            main()

    def test_main_rejects_nonpositive_ollama_timeout(self) -> None:
        with (
            patch.object(sys, "argv", ["pipeline", "--ollama-timeout", "0"]),
            self.assertRaisesRegex(SystemExit, "--ollama-timeout deve ser maior que zero"),
        ):
            main()

    def test_parse_args_reads_training_and_parquet_options(self) -> None:
        with patch(
            "sys.argv",
            [
                "pipeline",
                "--source-parquet",
                "source.parquet",
                "--parquet-dir",
                "parquets",
                "--parquet-text-column",
                "content",
                "--source-dir",
                "archives",
                "--training-model-dir",
                "models",
                "--db-path",
                "mapping.sqlite",
                "--model-name",
                "test-model",
                "--rounds",
                "dt1",
                "dt2",
                "--train-model",
                "--base-model",
                "local/base",
                "--epochs",
                "2.5",
                "--finetuning-method",
                "qlora",
                "--lora-rank",
                "4",
                "--lora-alpha",
                "8",
                "--lora-dropout",
                "0.1",
                "--lora-target-modules",
                "q_proj",
                "v_proj",
                "--training-precision",
                "bf16",
                "--eval-split-ratio",
                "0.2",
                "--seed",
                "17",
                "--no-gradient-checkpointing",
                "--keep-work-artifacts",
                "--export-parquet",
                "--parquet-compression",
                "zstd",
            ],
        ):
            args = parse_args()

        self.assertEqual(args.source_parquet, Path("source.parquet"))
        self.assertEqual(args.parquet_dir, Path("parquets"))
        self.assertEqual(args.parquet_text_column, "content")
        self.assertEqual(args.source_dir, Path("archives"))
        self.assertEqual(args.training_model_dir, Path("models"))
        self.assertEqual(args.db_path, Path("mapping.sqlite"))
        self.assertEqual(args.model_name, "test-model")
        self.assertEqual(args.rounds, ["dt1", "dt2"])
        self.assertTrue(args.train_model)
        self.assertEqual(args.base_model, "local/base")
        self.assertEqual(args.epochs, 2.5)
        self.assertEqual(args.finetuning_method, "qlora")
        self.assertEqual(args.lora_target_modules, ["q_proj", "v_proj"])
        self.assertEqual(args.training_precision, "bf16")
        self.assertEqual(args.seed, 17)
        self.assertTrue(args.no_gradient_checkpointing)
        self.assertTrue(args.keep_work_artifacts)
        self.assertTrue(args.export_parquet)
        self.assertEqual(args.parquet_compression, "zstd")

    def test_main_passes_options_and_prints_pipeline_summary(self) -> None:
        pipeline_result = {
            "source_parquet": "source.parquet",
            "source_dir": "archives",
            "training_model_dir": "models",
            "rounds_processed": ["dt1"],
            "snapshots": [{"round": "dt1", "modelfile": "snapshot.modelfile"}],
            "releases": [{"release_name": "RELEASE_1", "modelfile": "release.modelfile"}],
            "final": {"modelfile": "final.modelfile"},
        }
        stdout = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "pipeline",
                    "--source-parquet",
                    "source.parquet",
                    "--source-dir",
                    "archives",
                    "--training-model-dir",
                    "models",
                    "--db-path",
                    "mapping.sqlite",
                    "--rounds",
                    "dt1",
                    "--train-model",
                    "--finetuning-method",
                    "qlora",
                    "--no-gradient-checkpointing",
                    "--parquet-text-column",
                    "content",
                    "--parquet-dir",
                    "parquets",
                ],
            ),
            patch(
                "src.app_ia.pipeline.cli.run_training_pipeline",
                return_value=pipeline_result,
            ) as run_pipeline,
            redirect_stdout(stdout),
        ):
            main()

        kwargs = run_pipeline.call_args.kwargs
        self.assertEqual(kwargs["source_dir"], Path("archives"))
        self.assertEqual(kwargs["training_model_dir"], Path("models"))
        self.assertEqual(kwargs["db_path"], Path("mapping.sqlite"))
        self.assertEqual(kwargs["rounds"], ["dt1"])
        self.assertTrue(kwargs["train_model"])
        self.assertEqual(kwargs["source_parquet"], Path("source.parquet"))
        self.assertEqual(kwargs["parquet_text_column"], "content")
        self.assertEqual(kwargs["parquet_dir"], Path("parquets"))
        self.assertEqual(kwargs["fine_tuning_config"].method, "qlora")
        self.assertFalse(kwargs["fine_tuning_config"].gradient_checkpointing)
        self.assertFalse(kwargs["keep_work_artifacts"])
        self.assertFalse(kwargs["export_parquet"])
        self.assertEqual(kwargs["parquet_compression"], "snappy")
        self.assertIn("Origem: source.parquet", stdout.getvalue())
        self.assertIn("Snapshot dt1: snapshot.modelfile", stdout.getvalue())
        self.assertIn("RELEASE_1: release.modelfile", stdout.getvalue())
        self.assertIn("FINAL: final.modelfile", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
