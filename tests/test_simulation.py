from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

from src.app_simulation.simulation import discover_models, score_character_overlap, simulate


class DiscoverModelsTests(unittest.TestCase):
    def test_character_overlap_score_is_f1_not_recall_only(self) -> None:
        self.assertAlmostEqual(score_character_overlap("你好", "你好吗"), 0.8)
        self.assertEqual(score_character_overlap("你好", "abc"), 0.0)

    def test_uses_catalog_order_and_names_instead_of_discovering_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            entries = {
                "snapshots/dt1_snapshot/Modelfile.dt1.snapshot": ("dt1_snapshot", "snapshot"),
                "releases/RELEASE_1/Modelfile.RELEASE_1": ("RELEASE_1", "release"),
                "final/FINAL/Modelfile.FINAL": ("FINAL", "final"),
            }
            for relative_path in entries:
                modelfile = model_root / relative_path
                modelfile.parent.mkdir(parents=True, exist_ok=True)
                modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")

            unlisted = model_root / "snapshots" / "dt2_snapshot" / "Modelfile.dt2.snapshot"
            unlisted.parent.mkdir(parents=True)
            unlisted.write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text(
                "FINAL\n\ndt1_snapshot\nRELEASE_1\n",
                encoding="utf-8",
            )

            models = discover_models(model_root)

            self.assertEqual(
                [(model["name"], model["kind"]) for model in models],
                [("FINAL", "final"), ("dt1_snapshot", "snapshot"), ("RELEASE_1", "release")],
            )
            self.assertEqual([Path(model["modelfile"]).name for model in models], [
                "Modelfile.FINAL",
                "Modelfile.dt1.snapshot",
                "Modelfile.RELEASE_1",
            ])

    def test_empty_catalog_does_not_discover_stale_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            stale_model = model_root / "snapshots" / "dt1_snapshot" / "Modelfile.dt1.snapshot"
            stale_model.parent.mkdir(parents=True)
            stale_model.write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text("", encoding="utf-8")

            self.assertEqual(discover_models(model_root), [])

    def test_discovers_legacy_models_when_catalog_is_absent(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            modelfiles = (
                model_root / "snapshots" / "dt1_snapshot" / "Modelfile.dt1.snapshot",
                model_root / "release" / "Modelfile.release",
            )
            for modelfile in modelfiles:
                modelfile.parent.mkdir(parents=True, exist_ok=True)
                modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")

            models = discover_models(model_root)

            self.assertEqual([model["name"] for model in models], ["dt1_snapshot", "release"])

    def test_raises_when_catalog_references_missing_modelfile(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            (model_root / "ia_llama_models.txt").write_text("dt1_snapshot\n", encoding="utf-8")

            with self.assertRaises(FileNotFoundError):
                discover_models(model_root)

    def test_discovery_marks_trained_snapshots_releases_and_final_as_peft(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir) / "models"
            adapter_dir = (model_root / "snapshots" / "dt1_snapshot" / "checkpoint").resolve()
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")

            entries = {
                "snapshots/dt1_snapshot/Modelfile.dt1.snapshot": (
                    "snapshots/dt1_snapshot/dt1_snapshot_manifest.json",
                    {
                        "training": {
                            "status": "trained",
                            "artifact_type": "peft_adapter",
                            "output_dir": str(adapter_dir),
                            "method": "qlora",
                            "precision": "bf16",
                            "config": {"base_model": "local/base"},
                        }
                    },
                ),
                "releases/RELEASE_1/Modelfile.RELEASE_1": (
                    "releases/RELEASE_1/RELEASE_1_manifest.json",
                    {
                        "trained_model": {
                            "adapter_dir": str(adapter_dir),
                            "base_model": "local/base",
                            "method": "qlora",
                            "precision": "bf16",
                        }
                    },
                ),
                "final/FINAL/Modelfile.FINAL": (
                    "final/FINAL/FINAL_manifest.json",
                    {
                        "trained_model": {
                            "adapter_dir": str(adapter_dir),
                            "base_model": "local/base",
                            "method": "qlora",
                            "precision": "bf16",
                        }
                    },
                ),
            }
            for modelfile, (manifest, content) in entries.items():
                model_file = model_root / modelfile
                model_file.parent.mkdir(parents=True, exist_ok=True)
                model_file.write_text("FROM llama3:8b\n", encoding="utf-8")
                manifest_path = model_root / manifest
                manifest_path.write_text(json.dumps(content), encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text(
                "dt1_snapshot\nRELEASE_1\nFINAL\n",
                encoding="utf-8",
            )

            models = discover_models(model_root)

            self.assertEqual([model["backend"] for model in models], ["transformers_peft"] * 3)
            self.assertEqual(
                [model["trained_model"]["method"] for model in models],
                ["qlora", "qlora", "qlora"],
            )
            self.assertEqual(
                [model["trained_model"]["adapter_dir"] for model in models],
                [str(adapter_dir)] * 3,
            )

    def test_simulate_runs_trained_adapter_without_creating_ollama_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_root = base_dir / "models"
            final_dir = model_root / "final" / "FINAL"
            adapter_dir = (model_root / "snapshots" / "dt1_snapshot" / "checkpoint").resolve()
            final_dir.mkdir(parents=True)
            adapter_dir.mkdir(parents=True)
            (adapter_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter_dir / "adapter_model.safetensors").write_bytes(b"weights")
            (final_dir / "Modelfile.FINAL").write_text("FROM llama3:8b\n", encoding="utf-8")
            (final_dir / "FINAL_manifest.json").write_text(
                json.dumps(
                    {
                        "trained_model": {
                            "adapter_dir": str(adapter_dir),
                            "base_model": "local/base",
                            "method": "lora",
                            "precision": "fp32",
                        }
                    }
                ),
                encoding="utf-8",
            )
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = base_dir / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")
            fake_runner = Mock()
            fake_runner.run.return_value = {
                "phrase": "你好",
                "response": "你好",
                "stderr": "",
                "return_code": 0,
                "started_at": "2026-10-20T10:00:00+00:00",
                "completed_at": "2026-10-20T10:00:01+00:00",
                "ok": True,
                "score": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "recognized_characters": ["你", "好"],
            }

            with (
                patch("src.app_simulation.simulation.TransformersAdapterRunner", return_value=fake_runner) as runner,
                patch("src.app_simulation.simulation.subprocess.run") as ollama_create,
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=base_dir / "simulations",
                    phrases_path=phrases_path,
                    count=1,
                )

            runner.assert_called_once_with(
                {
                    "adapter_dir": str(adapter_dir),
                    "base_model": "local/base",
                    "method": "lora",
                    "precision": "fp32",
                }
            )
            fake_runner.run.assert_called_once_with("你好")
            ollama_create.assert_not_called()
            self.assertEqual(result["models"][0]["backend"], "transformers_peft")

    def test_simulate_saves_complete_timestamped_results(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_root = base_dir / "models"
            modelfile = model_root / "final" / "FINAL" / "Modelfile.FINAL"
            modelfile.parent.mkdir(parents=True)
            modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = base_dir / "phrases.json"
            phrases_path.write_text(json.dumps(["你好", "世界"]), encoding="utf-8")
            output_dir = base_dir / "simulations"
            ollama_result = subprocess.CompletedProcess(
                args=["ollama", "create"], returncode=0, stdout="", stderr=""
            )
            phrase_result = {
                "phrase": "你好",
                "response": "你好",
                "stderr": "",
                "return_code": 0,
                "started_at": "2026-10-20T10:00:00+00:00",
                "completed_at": "2026-10-20T10:00:01+00:00",
                "ok": True,
                "score": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "recognized_characters": ["你", "好"],
            }

            with (
                patch("src.app_simulation.simulation.subprocess.run", return_value=ollama_result),
                patch("src.app_simulation.simulation.run_ollama", return_value=phrase_result),
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=output_dir,
                    phrases_path=phrases_path,
                    count=2,
                    timeout=30,
                    threshold=0.7,
                )

            result_path = Path(result["result_file"])
            self.assertRegex(result_path.name, r"^\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}\.json$")
            self.assertEqual(result_path.parent, output_dir)
            saved_result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_result["phrase_count"], 2)
            self.assertEqual(saved_result["threshold"], 0.7)
            self.assertEqual(saved_result["timeout"], 30)
            self.assertEqual(saved_result["models"][0]["name"], "FINAL")
            self.assertEqual(saved_result["models"][0]["summary"]["above_threshold"], 2)
            self.assertEqual(saved_result["models"][0]["summary"]["average_precision"], 1.0)
            self.assertEqual(saved_result["models"][0]["summary"]["average_recall"], 1.0)
            self.assertEqual(len(saved_result["models"][0]["results"]), 2)
            self.assertEqual(saved_result["models"][0]["results"][0]["recognized_characters"], ["你", "好"])


if __name__ == "__main__":
    unittest.main()
