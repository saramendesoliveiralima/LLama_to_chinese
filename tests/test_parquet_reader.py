"""Testes unitários para o leitor de arquivos Parquet (parquet_reader.py)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from src.app_ia.parquet_reader import (
    ParquetReader,
    read_parquet_metadata,
    stream_parquet_texts,
)


def create_sample_parquet(
    file_path: Path,
    texts: list[str],
    col_name: str = "text",
    extra_cols: dict[str, list[str]] | None = None,
) -> Path:
    """Gera um arquivo parquet temporário para testes."""
    data = {col_name: texts}
    if extra_cols:
        data.update(extra_cols)
    table = pa.Table.from_pydict(data)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(file_path))
    return file_path


class ParquetReaderTest(unittest.TestCase):
    def test_reader_resolves_single_file_and_reads_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pq_file = Path(temp_dir) / "test.parquet"
            create_sample_parquet(pq_file, ["你好", "世界", "测试"])

            reader = ParquetReader(pq_file)
            self.assertEqual(len(reader.files), 1)
            self.assertEqual(reader.get_total_rows(), 3)

            infos = reader.inspect_files()
            self.assertEqual(len(infos), 1)
            self.assertEqual(infos[0].num_rows, 3)
            self.assertIn("text", infos[0].columns)

    def test_reader_resolves_directory_and_multiple_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            f1 = base / "part1.parquet"
            f2 = base / "part2.parquet"
            create_sample_parquet(f1, ["文本一", "文本二"])
            create_sample_parquet(f2, ["文本三", "文本四", "文本五"])

            reader_dir = ParquetReader(base)
            self.assertEqual(len(reader_dir.files), 2)
            self.assertEqual(reader_dir.get_total_rows(), 5)

            reader_list = ParquetReader([f1, f2])
            self.assertEqual(len(reader_list.files), 2)
            self.assertEqual(reader_list.get_total_rows(), 5)

    def test_reader_raises_for_invalid_or_missing_path(self) -> None:
        with self.assertRaises(FileNotFoundError):
            ParquetReader("/caminho/inexistente/dataset.parquet")

        with tempfile.TemporaryDirectory() as temp_dir:
            txt_file = Path(temp_dir) / "arquivo.txt"
            txt_file.write_text("nao parquet", encoding="utf-8")
            with self.assertRaises(ValueError):
                ParquetReader(txt_file)

    def test_reader_validates_list_sources_and_empty_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            parquet_file = create_sample_parquet(base / "nested" / "data.parquet", ["文本"])

            reader = ParquetReader([base / "nested", parquet_file])
            self.assertEqual(reader.files, [parquet_file])

            with self.assertRaises(FileNotFoundError):
                ParquetReader([base / "missing"])

            empty_dir = base / "empty"
            empty_dir.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "Nenhum arquivo Parquet"):
                ParquetReader(empty_dir)

            text_file = base / "not-parquet.txt"
            text_file.write_text("data", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                ParquetReader._resolve_source_files([text_file])

    def test_reader_validates_offsets_and_skips_null_or_blank_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            first = base / "first.parquet"
            second = base / "second.parquet"
            table1 = pa.Table.from_pydict({"text": ["one", "two"]})
            table2 = pa.Table.from_pydict({"text": [None, " ", "three"]})
            pq.write_table(table1, first)
            pq.write_table(table2, second)

            reader = ParquetReader([first, second])
            with self.assertRaisesRegex(ValueError, "offset não pode ser negativo"):
                list(reader.iter_texts(offset=-1))
            self.assertEqual(list(reader.iter_texts(max_records=0)), [])

            values = list(reader.iter_texts(offset=2))
            self.assertEqual([item["text"] for item in values], ["three"])
            self.assertEqual(values[0]["index"], 0)

    def test_reader_iter_texts_with_limits_and_offset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pq_file = Path(temp_dir) / "corpus.parquet"
            records = [f"Linha {i}" for i in range(10)]
            create_sample_parquet(pq_file, records)

            reader = ParquetReader(pq_file)

            # Leitura completa
            all_items = list(reader.iter_texts())
            self.assertEqual(len(all_items), 10)
            self.assertEqual(all_items[0]["text"], "Linha 0")
            self.assertEqual(all_items[9]["text"], "Linha 9")

            # Offset e limite
            slice_items = list(reader.iter_texts(max_records=3, offset=4))
            self.assertEqual(len(slice_items), 3)
            self.assertEqual(slice_items[0]["text"], "Linha 4")
            self.assertEqual(slice_items[2]["text"], "Linha 6")

            # read_slice helper
            slice_helper = reader.read_slice(start=2, length=4)
            self.assertEqual(len(slice_helper), 4)
            self.assertEqual(slice_helper[0]["text"], "Linha 2")

    def test_reader_resolves_fallback_text_columns(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pq_file = Path(temp_dir) / "content.parquet"
            create_sample_parquet(pq_file, ["conteúdo a", "conteúdo b"], col_name="content")

            reader = ParquetReader(pq_file)
            items = list(reader.iter_texts())
            self.assertEqual(len(items), 2)
            self.assertEqual(items[0]["text"], "conteúdo a")

    def test_reader_raises_when_column_not_found(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pq_file = Path(temp_dir) / "invalid_cols.parquet"
            create_sample_parquet(pq_file, ["1", "2"], col_name="id_only")

            reader = ParquetReader(pq_file)
            with self.assertRaises(KeyError):
                list(reader.iter_texts(text_column="coluna_que_nao_existe"))

    def test_read_parquet_metadata_and_stream_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pq_file = Path(temp_dir) / "sample.parquet"
            create_sample_parquet(pq_file, ["teste1", "teste2"])

            meta = read_parquet_metadata(pq_file)
            self.assertEqual(meta["files_count"], 1)
            self.assertEqual(meta["total_rows"], 2)

            texts = list(stream_parquet_texts(pq_file, max_records=1))
            self.assertEqual(len(texts), 1)
            self.assertEqual(texts[0]["text"], "teste1")


if __name__ == "__main__":
    unittest.main()
