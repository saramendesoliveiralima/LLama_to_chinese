from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.app_simulation.simulation import discover_models


class DiscoverModelsTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
