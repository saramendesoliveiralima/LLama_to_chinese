"""Testes unitários para o módulo organizar_pasta_de_treinamento.py."""

from __future__ import annotations

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.app_ia.pipeline.config import ROUND_SIZES
from src.app_organizer.organizar_pasta_de_treinamento import (
    DATASET_SIZES,
    clean_target_tree,
    collect_source_files,
    copy_flat_dataset,
    main,
    organize_training_data,
    zip_dataset,
)


class OrganizarPastaDeTreinamentoTest(unittest.TestCase):
    def test_dataset_sizes_match_snapshot_rounds(self) -> None:
        self.assertEqual(
            DATASET_SIZES,
            {"dt1": 50, "dt2": 100, "dt3": 200, "dt4": 400, "dt5": 800},
        )
        self.assertEqual(DATASET_SIZES, dict(ROUND_SIZES))

    def test_collect_source_files_raises_on_missing_dir(self) -> None:
        missing_dir = Path("/path/that/definitely/does/not/exist/99999")
        with self.assertRaises(FileNotFoundError):
            collect_source_files(missing_dir)

    def test_collect_source_files_sorts_and_filters_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir)
            sub_b = source / "b_folder"
            sub_a = source / "a_folder"
            sub_b.mkdir()
            sub_a.mkdir()

            file_2 = sub_b / "file_2.txt"
            file_1 = sub_a / "file_1.txt"
            file_3 = source / "root_file.txt"

            file_2.write_text("b", encoding="utf-8")
            file_1.write_text("a", encoding="utf-8")
            file_3.write_text("root", encoding="utf-8")

            files = collect_source_files(source)
            relative_names = [f.relative_to(source).as_posix() for f in files]

            self.assertEqual(
                relative_names,
                ["a_folder/file_1.txt", "b_folder/file_2.txt", "root_file.txt"],
            )

    def test_clean_target_tree_cleans_only_dt_items(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(temp_dir)
            dt_dir = target / "dt1"
            dt_dir.mkdir()
            (dt_dir / "sample.txt").write_text("content", encoding="utf-8")

            dt_file = target / "dt_custom_file.tmp"
            dt_file.write_text("data", encoding="utf-8")

            dt_zip = target / "dt1.zip"
            dt_zip.write_text("zipcontent", encoding="utf-8")

            keep_dir = target / "other_dir"
            keep_dir.mkdir()
            keep_file = target / "other_file.txt"
            keep_file.write_text("keep", encoding="utf-8")

            clean_target_tree(target)

            self.assertFalse(dt_dir.exists())
            self.assertFalse(dt_file.exists())
            self.assertFalse(dt_zip.exists())
            self.assertTrue(keep_dir.exists())
            self.assertTrue(keep_file.exists())

    def test_copy_flat_dataset_validates_count_greater_than_zero(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            copy_flat_dataset([], Path("/root"), Path("/target"), count=0)
        self.assertIn("maior que zero", str(ctx.exception))

    def test_copy_flat_dataset_validates_insufficient_files(self) -> None:
        source_files = [Path("f1.txt"), Path("f2.txt")]
        with self.assertRaises(ValueError) as ctx:
            copy_flat_dataset(source_files, Path("/root"), Path("/target"), count=3, offset=0)
        self.assertIn("Quantidade insuficiente", str(ctx.exception))

        with self.assertRaises(ValueError) as ctx:
            copy_flat_dataset(source_files, Path("/root"), Path("/target"), count=2, offset=1)
        self.assertIn("Quantidade insuficiente", str(ctx.exception))

    def test_copy_flat_dataset_formats_six_digit_names(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "source"
            target_dir = base / "target"
            source_dir.mkdir()

            f1 = source_dir / "orig1.txt"
            f2 = source_dir / "orig2.txt"
            f1.write_text("hello 1", encoding="utf-8")
            f2.write_text("hello 2", encoding="utf-8")

            copy_flat_dataset([f1, f2], source_dir, target_dir, count=2, offset=0)

            copied = sorted(target_dir.iterdir())
            self.assertEqual([c.name for c in copied], ["000001.txt", "000002.txt"])
            self.assertEqual((target_dir / "000001.txt").read_text(encoding="utf-8"), "hello 1")
            self.assertEqual((target_dir / "000002.txt").read_text(encoding="utf-8"), "hello 2")

    def test_zip_dataset_creates_valid_zip_archive(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            dataset_dir = base / "dt1"
            dataset_dir.mkdir()

            (dataset_dir / "000001.txt").write_text("char1", encoding="utf-8")
            (dataset_dir / "000002.txt").write_text("char2", encoding="utf-8")

            archive = zip_dataset(dataset_dir, "dt1")
            self.assertTrue(archive.exists())
            self.assertEqual(archive.name, "dt1.zip")

            with zipfile.ZipFile(archive, "r") as zf:
                namelist = sorted(zf.namelist())
                self.assertEqual(namelist, ["000001.txt", "000002.txt"])
                self.assertEqual(zf.read("000001.txt").decode("utf-8"), "char1")

    def test_organize_training_data_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "raw_source"
            target_dir = base / "output_target"
            source_dir.mkdir()

            # Cria 5 arquivos de amostra
            for i in range(1, 6):
                (source_dir / f"doc_{i}.txt").write_text(f"content {i}", encoding="utf-8")

            mock_sizes = {"dt1": 2, "dt2": 3}
            with patch("src.app_organizer.organizar_pasta_de_treinamento.DATASET_SIZES", mock_sizes):
                archives = organize_training_data(source_dir, target_dir)

            self.assertEqual(len(archives), 2)
            self.assertTrue((target_dir / "dt1.zip").exists())
            self.assertTrue((target_dir / "dt2.zip").exists())

            # dt1 deve conter 2 arquivos numerados 000001 e 000002
            with zipfile.ZipFile(target_dir / "dt1.zip", "r") as zf1:
                self.assertEqual(sorted(zf1.namelist()), ["000001.txt", "000002.txt"])

            # dt2 deve conter 3 arquivos numerados 000001, 000002 e 000003
            with zipfile.ZipFile(target_dir / "dt2.zip", "r") as zf2:
                self.assertEqual(sorted(zf2.namelist()), ["000001.txt", "000002.txt", "000003.txt"])

    def test_organize_training_data_creates_requested_snapshot_counts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            source_dir = base / "source"
            target_dir = base / "target"
            source_dir.mkdir()

            for index in range(sum(DATASET_SIZES.values())):
                (source_dir / f"doc_{index:04d}.txt").write_text(
                    f"content {index}",
                    encoding="utf-8",
                )

            archives = organize_training_data(source_dir, target_dir)

            self.assertEqual([archive.stem for archive in archives], list(DATASET_SIZES))
            for dataset_name, expected_count in DATASET_SIZES.items():
                with zipfile.ZipFile(target_dir / f"{dataset_name}.zip", "r") as archive:
                    self.assertEqual(
                        len(archive.namelist()),
                        expected_count,
                        f"{dataset_name} deve conter exatamente {expected_count} arquivos",
                    )

    def test_main_cli(self) -> None:
        with patch("src.app_organizer.organizar_pasta_de_treinamento.organize_training_data") as mock_org:
            mock_org.return_value = [Path("dt1.zip")]
            with patch("sys.argv", ["script.py", "--source", "/tmp/src", "--target", "/tmp/tgt"]):
                main()
            mock_org.assert_called_once_with(Path("/tmp/src"), Path("/tmp/tgt"))

    def test_main_cli_requires_source_and_target(self) -> None:
        with patch("sys.argv", ["script.py", "--source", "/tmp/src"]):
            with self.assertRaises(SystemExit):
                main()

    def test_app_ia_command_delegates_to_organizer(self) -> None:
        from src.app_ia.__main__ import main as app_main

        with patch("src.app_ia.__main__.organizar_pasta_de_treinamento.main") as mock_main:
            app_main(["organizar-pasta", "--source", "/tmp/src", "--target", "/tmp/tgt"])

        mock_main.assert_called_once_with(["--source", "/tmp/src", "--target", "/tmp/tgt"])

    def test_app_ia_canonical_command_delegates_to_organizer(self) -> None:
        from src.app_ia.__main__ import main as app_main

        with patch("src.app_ia.__main__.organizar_pasta_de_treinamento.main") as mock_main:
            app_main(["organize", "--source", "/tmp/src", "--target", "/tmp/tgt"])

        mock_main.assert_called_once_with(["--source", "/tmp/src", "--target", "/tmp/tgt"])

    def test_app_ia_organizer_cli_requires_source_and_target(self) -> None:
        from src.app_ia.__main__ import main as app_main

        with self.assertRaises(SystemExit):
            app_main(["organize", "--source", "/tmp/src"])

if __name__ == "__main__":
    unittest.main()
