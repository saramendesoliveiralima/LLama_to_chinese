"""Testes unitários para geração de datasets e CLI legada."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from importlib import import_module
from pathlib import Path
from unittest.mock import Mock, patch

from src.app_ia.dataset_builder import (
    BASE_DIR,
    DEFAULT_DB_PATH,
    analyze_text_tokens,
    benchmark_dataset_compression,
    build_training_dataset,
    build_training_dataset_from_parquet,
    classify_token,
    convert_jsonl_to_finetuning_dataset,
    convert_jsonl_to_parquet,
    load_swpc_character_map,
    prepare_training_workspace,
    read_text_file,
    save_model_artifacts,
    to_relative_path,
)
from src.app_ia.services import DatasetService
from src.app_ia.services import ModelTrainingService
from src.app_ia import dataset_builder
from src.app_legados.app_training_dataset import parse_args as parse_dataset_args
import pyarrow as pa
import pyarrow.parquet as pq


class TrainingDatasetUnitTest(unittest.TestCase):
    def test_version_modules_expose_release_metadata(self) -> None:
        for module_name in ("src.version", "src.app_ia.version"):
            with self.subTest(module=module_name):
                version = import_module(module_name)
                self.assertRegex(version.__version__, r"^\d+\.\d+\.\d+$")
                self.assertRegex(version.__build_date__, r"^\d{4}-\d{2}-\d{2}$")

    def test_dataset_cli_parses_parquet_options(self) -> None:
        args = parse_dataset_args(
            ["--source-parquet", "assets/dataset/corpus.parquet", "--max-files", "5"]
        )

        self.assertEqual(args.source_parquet, Path("assets/dataset/corpus.parquet"))
        self.assertEqual(args.max_files, 5)

    def test_legacy_dataset_cli_parser(self) -> None:
        args = parse_dataset_args(["--max-files", "3"])

        self.assertEqual(args.max_files, 3)

    def test_default_database_path_is_assets_data(self) -> None:
        self.assertEqual(DEFAULT_DB_PATH, BASE_DIR / "assets" / "data" / "swpc_bnf_db.sqlite")

    def test_to_relative_path_handles_internal_and_external_paths(self) -> None:
        internal = BASE_DIR / "assets" / "training"
        self.assertEqual(to_relative_path(internal), "assets/training")

        external = Path("/tmp/outside_repo/data.txt")
        self.assertEqual(to_relative_path(external), str(external))
    def test_classify_token_categories(self) -> None:
        self.assertEqual(classify_token(" "), "space")
        self.assertEqual(classify_token("\n"), "space")
        self.assertEqual(classify_token("\t"), "space")

        self.assertEqual(classify_token("水"), "chinese")
        self.assertEqual(classify_token("国"), "chinese")
        self.assertEqual(classify_token("马"), "chinese")

        self.assertEqual(classify_token("0"), "digit")
        self.assertEqual(classify_token("9"), "digit")

        self.assertEqual(classify_token("a"), "latin")
        self.assertEqual(classify_token("Z"), "latin")

        for punct in ("。", "，", "；", "：", "！", "？", "、", "（", "）", "“", "”", "【", "】"):
            with self.subTest(punct=punct):
                self.assertEqual(classify_token(punct), "punctuation")

        self.assertEqual(classify_token("@"), "other")
        self.assertEqual(classify_token("~"), "other")
        self.assertEqual(classify_token("#"), "other")

    def test_read_text_file_normalizes_bom_and_line_breaks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            file_path = Path(temp_dir) / "sample.txt"
            raw_content = "\ufeffLinha 1\r\nLinha 2\rLinha 3\n"
            file_path.write_text(raw_content, encoding="utf-8")

            normalized = read_text_file(file_path)
            self.assertNotIn("\ufeff", normalized)
            self.assertNotIn("\r", normalized)
            self.assertEqual(normalized, "Linha 1\nLinha 2\nLinha 3")

    def test_load_swpc_character_map_from_db(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "test_swpc.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (
                        hanzi_id INTEGER,
                        code_id INTEGER,
                        position INTEGER
                    );
                    """
                )
                conn.execute("INSERT INTO hanzi VALUES (1, '水')")
                conn.execute("INSERT INTO hanzi VALUES (2, '晓')")
                conn.execute("INSERT INTO hanzi VALUES (3, NULL)")
                conn.execute("INSERT INTO swpc_code VALUES (10, '水')")
                conn.execute("INSERT INTO swpc_code VALUES (20, '日')")
                conn.execute("INSERT INTO swpc_code VALUES (21, '尧')")

                # 水 -> [水]
                conn.execute("INSERT INTO hanzi_swpc VALUES (1, 10, 1)")
                conn.execute("INSERT INTO hanzi_swpc VALUES (1, 10, 2)")
                # 晓 -> [日, 尧]
                conn.execute("INSERT INTO hanzi_swpc VALUES (2, 20, 1)")
                conn.execute("INSERT INTO hanzi_swpc VALUES (2, 21, 2)")
                conn.execute("INSERT INTO hanzi_swpc VALUES (3, 20, 1)")

            mapping = load_swpc_character_map(db_path)
            self.assertEqual(mapping.get("水"), ["水"])
            self.assertEqual(mapping.get("晓"), ["日", "尧"])
            self.assertNotIn("木", mapping)

    def test_load_swpc_character_map_raises_when_db_missing(self) -> None:
        missing_db = Path("/path/to/nonexistent/database.sqlite")
        with self.assertRaises(FileNotFoundError):
            load_swpc_character_map(missing_db)

    def test_analyze_text_tokens(self) -> None:
        swpc_map = {
            "水": ["水"],
            "木": ["木"],
        }
        text = " 水 木!1a "

        tokens, summary = analyze_text_tokens(text, swpc_map)

        self.assertEqual(len(tokens), 5)  # 5 caracteres sem contar espaços
        self.assertEqual(summary["char_count"], len(text))
        self.assertEqual(summary["non_space_char_count"], 5)
        self.assertEqual(summary["unique_characters"], 5)
        self.assertEqual(summary["chinese_token_count"], 2)
        self.assertEqual(summary["swpc_mapped_token_count"], 2)
        self.assertEqual(summary["swpc_mapping_rate"], 0.4)

        token_chars = [t["token"] for t in tokens]
        self.assertEqual(token_chars, ["水", "木", "!", "1", "a"])
        self.assertTrue(tokens[0]["has_swpc_mapping"])
        self.assertEqual(tokens[0]["swpc_components"], ["水"])
        self.assertFalse(tokens[2]["has_swpc_mapping"])

    def test_build_training_dataset_and_limits(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            training_dir = temp_path / "training"
            training_dir.mkdir()

            (training_dir / "001.txt").write_text("水木 123", encoding="utf-8")
            (training_dir / "002.txt").write_text("水", encoding="utf-8")
            (training_dir / "003.txt").write_text("木", encoding="utf-8")

            db_path = temp_path / "swpc.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    """
                )
                conn.execute("INSERT INTO hanzi VALUES (1, '水')")
                conn.execute("INSERT INTO swpc_code VALUES (10, '水')")
                conn.execute("INSERT INTO hanzi_swpc VALUES (1, 10, 1)")

            out_jsonl = temp_path / "out.jsonl"
            out_summary = temp_path / "summary.json"

            # Executa limitando a 2 arquivos
            result = build_training_dataset(
                training_dir=training_dir,
                db_path=db_path,
                output_jsonl=out_jsonl,
                output_summary=out_summary,
                max_files=2,
            )

            self.assertEqual(result["dataset_records"], 2)
            self.assertTrue(out_jsonl.exists())
            self.assertTrue(out_summary.exists())

            lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").strip().split("\n")]
            self.assertEqual(len(lines), 2)
            self.assertEqual(lines[0]["id"], "001")
            self.assertIn("token_analysis", lines[0])
            self.assertIn("summary", lines[0])
            self.assertIn("decoded", lines[0])
            self.assertEqual(lines[0]["decoded"]["word_count"], 2)

            summary_data = json.loads(out_summary.read_text(encoding="utf-8"))
            self.assertEqual(summary_data["files_processed"], 2)
            self.assertEqual(len(summary_data["files"]), 2)

    def test_build_training_dataset_reports_empty_files_to_callback(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            training_dir = base / "training"
            training_dir.mkdir()
            (training_dir / "001-empty.txt").write_text(" \n", encoding="utf-8")
            (training_dir / "002-valid.txt").write_text("水", encoding="utf-8")
            db_path = base / "swpc.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    """
                )
            progress = Mock()

            result = build_training_dataset(
                training_dir,
                db_path,
                base / "out.jsonl",
                base / "summary.json",
                progress_callback=progress,
            )

            self.assertEqual(result["dataset_records"], 1)
            self.assertEqual(progress.call_args_list, [unittest.mock.call(1, 2), unittest.mock.call(2, 2)])

    def test_build_training_dataset_missing_dir_raises(self) -> None:
        missing_dir = Path("/path/to/nonexistent/training")
        fake_db = Path("/fake/db.sqlite")
        with self.assertRaises(FileNotFoundError):
            build_training_dataset(
                training_dir=missing_dir,
                db_path=fake_db,
                output_jsonl=Path("out.jsonl"),
                output_summary=Path("summary.json"),
            )

    def test_convert_jsonl_to_finetuning_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            input_jsonl = temp_path / "dataset.jsonl"
            output_finetuning = temp_path / "finetuning.jsonl"

            records = [
                {
                    "id": "1",
                    "source_file": "1.txt",
                    "text": "水木",
                    "token_analysis": [
                        {
                            "token": "水",
                            "token_type": "chinese",
                            "swpc_components": ["水"],
                            "has_swpc_mapping": True,
                        }
                    ],
                    "summary": {
                        "unique_characters": 2,
                        "chinese_token_count": 2,
                        "swpc_mapped_token_count": 1,
                        "swpc_mapping_rate": 0.5,
                        "token_type_distribution": {"chinese": 2},
                    },
                },
                {
                    "id": "2",
                    "source_file": "2.txt",
                    "text": "雨",
                    "token_analysis": [],
                    "summary": {},
                },
            ]

            with input_jsonl.open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")

            result = convert_jsonl_to_finetuning_dataset(
                input_jsonl=input_jsonl,
                output_finetuning_path=output_finetuning,
                max_records=1,
            )

            self.assertEqual(result["records_generated"], 1)
            self.assertTrue(output_finetuning.exists())

            converted = [
                json.loads(line)
                for line in output_finetuning.read_text(encoding="utf-8").strip().split("\n")
            ]
            self.assertEqual(len(converted), 1)
            messages = converted[0]["messages"]
            self.assertEqual(len(messages), 3)
            self.assertEqual(messages[0]["role"], "system")
            self.assertEqual(messages[1]["role"], "user")
            self.assertEqual(messages[2]["role"], "assistant")
            self.assertIn("水木", messages[1]["content"])

            assistant_content = json.loads(messages[2]["content"])
            self.assertEqual(assistant_content["source_file"], "1.txt")
            self.assertIn("swpc_analysis", assistant_content)
            self.assertIn("decoded", assistant_content)

    def test_convert_jsonl_skips_empty_rows_and_stops_at_limit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            input_path = base / "input.jsonl"
            output_path = base / "nested" / "finetuning.jsonl"
            records = [
                {"text": "  "},
                {
                    "source_file": "first.txt",
                    "text": "水" * 3001,
                    "token_analysis": [
                        {"token": "水", "token_type": "chinese", "has_swpc_mapping": True}
                    ],
                },
                {"source_file": "second.txt", "text": "木"},
            ]
            input_path.write_text(
                "\n" + "\n".join(json.dumps(record, ensure_ascii=False) for record in records),
                encoding="utf-8",
            )

            result = convert_jsonl_to_finetuning_dataset(input_path, output_path, max_records=1)

            self.assertEqual(result["records_generated"], 1)
            converted = json.loads(output_path.read_text(encoding="utf-8"))
            user_message = converted["messages"][1]["content"]
            self.assertEqual(user_message.count("水"), 3000)
            assistant = json.loads(converted["messages"][2]["content"])
            self.assertEqual(
                assistant["swpc_analysis"]["top_swpc_mapped_tokens"],
                [{"token": "水", "token_type": "chinese", "swpc_components": []}],
            )

    def test_convert_jsonl_missing_input_raises(self) -> None:
        missing_input = Path("/path/to/nonexistent.jsonl")
        output_path = Path("out.jsonl")
        with self.assertRaises(FileNotFoundError):
            convert_jsonl_to_finetuning_dataset(missing_input, output_path)

    def test_prepare_training_workspace(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            training_root = Path(temp_dir) / "training_model"
            training_root.mkdir(parents=True, exist_ok=True)
            (training_root / "stale_file.txt").write_text("old", encoding="utf-8")
            sub = training_root / "sub"
            sub.mkdir()
            (sub / "nested.txt").write_text("nested", encoding="utf-8")

            prepared = prepare_training_workspace(training_root)
            self.assertEqual(prepared, training_root)
            self.assertTrue(training_root.exists())
            self.assertEqual(list(training_root.iterdir()), [])

            # Teste quando o diretório ainda não existe
            new_target = Path(temp_dir) / "brand_new_dir"
            prepared_new = prepare_training_workspace(new_target)
            self.assertEqual(prepared_new, new_target)
            self.assertTrue(new_target.exists())

    def test_save_model_artifacts_without_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint_dir = Path(temp_dir) / "checkpoint"
            gguf_path = checkpoint_dir / "custom_model.gguf"

            result = save_model_artifacts(
                model=None,
                tokenizer=None,
                checkpoint_dir=checkpoint_dir,
                gguf_path=gguf_path,
                model_name="test-llama-swpc",
            )

            self.assertEqual(result["status"], "saved")
            self.assertEqual(result["export_method"], "hf_checkpoint")
            self.assertEqual(result["gguf_export_status"], "deferred")
            self.assertTrue((checkpoint_dir / "Modelfile").exists())
            self.assertTrue((checkpoint_dir / "ollama_export_manifest.json").exists())

            manifest = json.loads((checkpoint_dir / "ollama_export_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["model_name"], "test-llama-swpc")
            self.assertIn("custom_model.gguf", manifest["gguf_path"])


    def test_build_training_dataset_from_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            db_path = base / "swpc.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    INSERT INTO hanzi (hanzi_id, character_char) VALUES (1, '水'), (2, '木');
                    INSERT INTO swpc_code (code_id, component_char) VALUES (10, '水'), (20, '木');
                    INSERT INTO hanzi_swpc (hanzi_id, code_id, position) VALUES (1, 10, 1), (2, 20, 1);
                    """
                )

            parquet_file = base / "corpus.parquet"
            table = pa.Table.from_pydict({"text": ["水木清华", "测试文本"]})
            pq.write_table(table, str(parquet_file))

            out_jsonl = base / "output.jsonl"
            out_summary = base / "summary.json"

            result = build_training_dataset_from_parquet(
                parquet_source=parquet_file,
                db_path=db_path,
                output_jsonl=out_jsonl,
                output_summary=out_summary,
                max_records=1,
            )

            self.assertEqual(result["dataset_records"], 1)
            self.assertTrue(out_jsonl.exists())
            self.assertTrue(out_summary.exists())

            lines = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").strip().split("\n")]
            self.assertEqual(len(lines), 1)
            self.assertEqual(lines[0]["text"], "水木清华")
            self.assertIn("token_analysis", lines[0])
            self.assertIn("summary", lines[0])
            self.assertIn("decoded", lines[0])

            summary_data = json.loads(out_summary.read_text(encoding="utf-8"))
            self.assertEqual(summary_data["dataset_size"], 1)
            self.assertEqual(summary_data["files_processed"], 1)

    def test_build_training_dataset_from_parquet_skips_empty_text(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            db_path = base / "swpc.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    """
                )
            source_file = base / "source.parquet"
            reader = Mock(
                files=[source_file],
                get_total_rows=Mock(return_value=1),
                iter_texts=Mock(
                    return_value=iter(
                        [
                            {
                                "index": 0,
                                "text": "",
                                "source_file": source_file.name,
                                "source_path": str(source_file),
                            }
                        ]
                    )
                ),
            )
            with patch.object(dataset_builder, "ParquetReader", return_value=reader):
                result = build_training_dataset_from_parquet(
                    source_file,
                    db_path,
                    base / "out.jsonl",
                    base / "summary.json",
                )

            self.assertEqual(result["dataset_records"], 0)
            self.assertEqual(result["aggregate_summary"]["dataset_size"], 0)
            self.assertEqual((base / "out.jsonl").read_text(encoding="utf-8"), "")

    def test_dataset_service_build_from_parquet(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            db_path = base / "swpc.sqlite"
            with sqlite3.connect(db_path) as conn:
                conn.executescript(
                    """
                    CREATE TABLE hanzi (hanzi_id INTEGER PRIMARY KEY, character_char TEXT);
                    CREATE TABLE swpc_code (code_id INTEGER PRIMARY KEY, component_char TEXT);
                    CREATE TABLE hanzi_swpc (hanzi_id INTEGER, code_id INTEGER, position INTEGER);
                    INSERT INTO hanzi (hanzi_id, character_char) VALUES (1, '水');
                    INSERT INTO swpc_code (code_id, component_char) VALUES (10, '水');
                    INSERT INTO hanzi_swpc (hanzi_id, code_id, position) VALUES (1, 10, 1);
                    """
                )

            parquet_file = base / "corpus.parquet"
            table = pa.Table.from_pydict({"text": ["水之歌"]})
            pq.write_table(table, str(parquet_file))

            service = DatasetService(db_path=db_path)
            res = service.build_from_parquet(
                parquet_source=parquet_file,
                output_jsonl=base / "out.jsonl",
                output_summary=base / "sum.json",
                output_finetuning=base / "ft.jsonl",
            )
            self.assertEqual(res["dataset_records"], 1)
            self.assertTrue((base / "ft.jsonl").exists())

    def test_services_delegate_build_and_model_training(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            expected_dataset = {"dataset_records": 1}
            with (
                patch("src.app_ia.services.build_training_dataset", return_value=expected_dataset) as build,
                patch(
                    "src.app_ia.services.convert_jsonl_to_finetuning_dataset",
                    return_value={"records_generated": 1},
                ) as convert,
            ):
                result = DatasetService(base / "db.sqlite").build(
                    base / "training",
                    base / "out.jsonl",
                    base / "summary.json",
                    base / "finetuning.jsonl",
                    max_files=2,
                )

            self.assertEqual(result["finetuning"]["records_generated"], 1)
            build.assert_called_once()
            convert.assert_called_once()

            engine = Mock()
            engine.train.return_value = {"status": "trained"}
            with patch("src.app_ia.services.FineTuningEngine", return_value=engine) as engine_factory:
                training_service = ModelTrainingService()
                trained = training_service.train(
                    base / "input.jsonl",
                    base / "checkpoint",
                    base / "initial-adapter",
                )

            engine_factory.assert_called_once()
            self.assertEqual(trained, {"status": "trained"})
            engine.train.assert_called_once_with(
                base / "input.jsonl",
                base / "checkpoint",
                base / "initial-adapter",
            )

    def test_convert_jsonl_to_parquet_creates_compressed_file_and_preserves_records(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            jsonl_path = base / "sample.jsonl"
            pq_path = base / "sample.parquet"

            with self.assertRaises(FileNotFoundError):
                convert_jsonl_to_parquet(base / "inexistent.jsonl", pq_path)

            records = [
                {"id": 1, "text": "测试1", "list": [1, 2]},
                {"id": 2, "text": "测试2", "list": [3, 4]},
                {"id": 3, "text": "测试3", "list": [5, 6]},
            ]
            with jsonl_path.open("w", encoding="utf-8") as f:
                for item in records:
                    f.write(json.dumps(item) + "\n")

            result = convert_jsonl_to_parquet(jsonl_path, pq_path, compression="snappy", batch_size=2)
            self.assertEqual(result["total_records"], 3)
            self.assertEqual(result["compression"], "snappy")
            self.assertTrue(pq_path.exists())

            read_table = pq.read_table(str(pq_path))
            pylist = read_table.to_pylist()
            self.assertEqual(pylist, records)

            # Arquivo vazio
            empty_jsonl = base / "empty.jsonl"
            empty_jsonl.write_text("", encoding="utf-8")
            empty_pq = base / "empty.parquet"
            empty_res = convert_jsonl_to_parquet(empty_jsonl, empty_pq)
            self.assertEqual(empty_res["total_records"], 0)
            self.assertTrue(empty_pq.exists())

    def test_benchmark_dataset_compression_evaluates_formats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base = Path(temp_dir)
            jsonl_path = base / "data.jsonl"

            with self.assertRaises(FileNotFoundError):
                benchmark_dataset_compression(base / "missing.jsonl")

            with jsonl_path.open("w", encoding="utf-8") as f:
                for i in range(10):
                    f.write(json.dumps({"id": i, "content": "文字" * 30}) + "\n")

            bench = benchmark_dataset_compression(jsonl_path, output_dir=base / "bench_out")
            self.assertIn("original_jsonl", bench)
            self.assertIn("jsonl_gzip", bench)
            self.assertIn("parquet", bench)
            self.assertIn("snappy", bench["parquet"])
            self.assertIn("zstd", bench["parquet"])
            self.assertIn("gzip", bench["parquet"])
            self.assertTrue(Path(bench["jsonl_gzip"]["path"]).exists())
            self.assertTrue(Path(bench["parquet"]["snappy"]["path"]).exists())


if __name__ == "__main__":
    unittest.main()
