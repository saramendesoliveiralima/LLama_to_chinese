from __future__ import annotations

import csv
import json
import io
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch
from pathlib import Path

from src.app_experimento.experimento import (
    DEFAULT_FINAL_TEST_OUTPUT,
    DEFAULT_FINAL_TEST_PDF,
    TransformersAdapterRunner,
    build_final_test_prompt,
    _resolve_trained_model,
    compare_token_components,
    discover_models,
    extract_pdf_text,
    load_phrase_cases,
    load_phrases,
    main,
    run_ollama,
    score_character_overlap,
    simulate,
    simulate_phrase_directory,
)
from src.app_experimento.p11_p12 import (
    audit_p11_p12_dataset,
    ebnf_literal,
    exact_mcnemar,
    extract_p11_p12_dataset,
    package_experiment_output,
    prepare_finetuning_jsonl,
    score_prediction,
    wilson_interval,
)
from src.app_experimento.p09_p10 import prepare_p09_p10_jsonl
from src.app_experimento.p07_p08 import SOURCE_SHA, PREP_SHA
from src.app_experimento.p05_p06 import build_p05_training, build_p06_training
from src.app_experimento.p04 import convert_p04_messages
from src.app_experimento.pilot_baseline import audit_pilot02_p03, prepare_pilot02_jsonl
from src.app_experimento.model_loader import resolve_hf_token
from src.app_experimento.migration_status import verify_migration
from src.app_experimento.evaluation import exact_score, normalize_response, package_output
from src.app_experimento.draft_protocol import read_protocol
from src.app_experimento.notebook_migration import build_migration_manifest


class DirectorySimulationTests(unittest.TestCase):
    def test_load_phrase_cases_matches_expected_by_filename(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            phrase_dir = root / "frases"
            expected_dir = root / "esperada"
            phrase_dir.mkdir()
            expected_dir.mkdir()
            (phrase_dir / "frase_001.txt").write_text("你好", encoding="utf-8")
            (expected_dir / "frase_001.json").write_text(
                json.dumps({
                    "frase": "你好",
                    "tokens": ["你好"],
                    "decodificacao": {
                        "words": [{"word": "你好", "swpc_components": ["你", "好"]}],
                    },
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            (expected_dir / "index.json").write_text("[]", encoding="utf-8")

            cases = load_phrase_cases(phrase_dir, expected_dir)

            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0]["phrase"], "你好")
            self.assertEqual(cases[0]["expected_path"].name, "frase_001.json")

    def test_compare_token_components_reports_missing_and_extra_parts(self) -> None:
        expected = {
            "tokens": ["你好", "人"],
            "decodificacao": {
                "words": [
                    {
                        "word": "你好",
                        "characters": [
                            {"char": "你", "swpc_components": ["口"], "children": []},
                            {"char": "好", "swpc_components": ["子"], "children": []},
                        ],
                    },
                    {
                        "word": "人",
                        "characters": [{"char": "人", "swpc_components": ["人"], "children": []}],
                    },
                ],
            },
        }
        actual = {
            "tokens": ["你好", "大"],
            "token_trees": [
                {
                    "token": "你好",
                    "characters": [
                        {"char": "你", "components": ["口"], "children": []},
                        {"char": "好", "components": ["子"], "children": []},
                    ],
                },
                {
                    "token": "大",
                    "characters": [{"char": "大", "components": ["大"], "children": []}],
                },
            ],
        }

        comparison = compare_token_components(expected, actual)

        self.assertEqual(comparison["tokens"]["missing"], ["人"])
        self.assertEqual(comparison["tokens"]["extra"], ["大"])
        self.assertEqual(comparison["token_characters"]["correct_count"], 2)
        self.assertEqual(comparison["token_characters"]["missing"], ["人"])
        self.assertEqual(comparison["components"]["missing"], ["人"])
        self.assertEqual(comparison["components"]["extra"], ["大"])
        self.assertEqual(comparison["tree_nodes"]["correct_count"], 2)
        self.assertFalse(comparison["exact"])
        self.assertGreater(comparison["combined_f1"], 0)

    def test_tree_metrics_credit_matching_branch_when_parent_diverges(self) -> None:
        expected = {
            "tokens": ["甲"],
            "decodificacao": {
                "words": [{
                    "word": "甲",
                    "characters": [{
                        "char": "甲",
                        "swpc_components": ["乙", "丙"],
                        "children": [
                            {"char": "乙", "swpc_components": ["乙"], "children": []},
                            {"char": "丙", "swpc_components": ["丙"], "children": []},
                        ],
                    }],
                }],
            },
        }
        actual = {
            "tokens": ["甲"],
            "token_trees": [{
                "token": "甲",
                "characters": [{
                    "char": "甲",
                    "components": ["乙", "丁"],
                    "children": [
                        {"char": "乙", "components": ["乙"], "children": []},
                        {"char": "丁", "components": ["丁"], "children": []},
                    ],
                }],
            }],
        }

        comparison = compare_token_components(expected, actual)

        self.assertEqual(comparison["tree_nodes"]["correct_count"], 1)
        self.assertEqual(comparison["tree_nodes"]["missing_count"], 2)
        self.assertEqual(comparison["tree_nodes"]["extra_count"], 2)
        self.assertFalse(comparison["exact"])
        self.assertGreater(comparison["tree_nodes"]["f1"], 0)

    def test_directory_simulation_saves_per_model_json_and_tsv_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            phrase_dir = root / "frases"
            expected_dir = root / "esperada"
            model_root = root / "models"
            phrase_dir.mkdir()
            expected_dir.mkdir()
            model_root.mkdir()
            (phrase_dir / "frase_001.txt").write_text("你好", encoding="utf-8")
            (phrase_dir / "frase_002.txt").write_text("世界", encoding="utf-8")
            (expected_dir / "frase_001.json").write_text(
                json.dumps({
                    "frase": "你好",
                    "tokens": ["你", "好"],
                    "decodificacao": {
                        "words": [
                            {
                                "word": "你",
                                "characters": [{"char": "你", "swpc_components": ["你"], "children": []}],
                            },
                            {
                                "word": "好",
                                "characters": [{"char": "好", "swpc_components": ["好"], "children": []}],
                            },
                        ],
                    },
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            (expected_dir / "frase_002.json").write_text(
                json.dumps({
                    "frase": "世界",
                    "tokens": ["世", "界"],
                    "decodificacao": {
                        "words": [
                            {
                                "word": "世",
                                "characters": [{"char": "世", "swpc_components": ["世"], "children": []}],
                            },
                            {
                                "word": "界",
                                "characters": [{"char": "界", "swpc_components": ["界"], "children": []}],
                            },
                        ],
                    },
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            with (
                patch(
                    "src.app_experimento.experimento.discover_models",
                    return_value=[{
                        "name": "FINAL",
                        "kind": "final",
                        "backend": "ollama",
                        "ollama_model": "trained:final",
                    }],
                ),
                patch(
                    "src.app_experimento.experimento.run_ollama_prompt",
                    side_effect=[
                        {
                            "response": json.dumps({
                                "tokens": [
                                    {
                                        "token": "你",
                                        "characters": [{"char": "你", "components": ["你"], "children": []}],
                                    },
                                    {
                                        "token": "好",
                                        "characters": [{"char": "好", "components": ["好"], "children": []}],
                                    },
                                ],
                            }, ensure_ascii=False),
                            "ok": True,
                            "stderr": "",
                            "started_at": "2026-11-28T00:00:00+00:00",
                            "completed_at": "2026-11-28T00:00:01+00:00",
                        },
                        {
                            "response": "世界",
                            "ok": True,
                            "stderr": "",
                            "started_at": "2026-11-28T00:00:00+00:00",
                            "completed_at": "2026-11-28T00:00:01+00:00",
                        },
                    ],
                ),
            ):
                stdout = io.StringIO()
                with redirect_stdout(stdout):
                    result = simulate_phrase_directory(
                        model_root=model_root,
                        phrase_dir=phrase_dir,
                        expected_dir=expected_dir,
                        obtained_dir=root / "obtida",
                        comparison_dir=root / "comparada",
                    )

            progress = stdout.getvalue()
            self.assertIn("Modelo: FINAL", progress)
            self.assertIn("Frase frase_001: 你好", progress)
            self.assertIn("Frase frase_002: 世界", progress)
            self.assertIn("Ranking final:", progress)

            response_files = sorted((root / "obtida" / "FINAL").glob("*/frase_*.json"))
            self.assertEqual(len(response_files), 2)
            saved_response = json.loads(response_files[0].read_text(encoding="utf-8"))
            invalid_response = json.loads(response_files[1].read_text(encoding="utf-8"))
            self.assertEqual(saved_response["response_tokens"], ["你", "好"])
            self.assertTrue(saved_response["comparison"]["exact"])
            self.assertFalse(invalid_response["format_ok"])
            self.assertEqual(invalid_response["response_tokens"], [])
            self.assertEqual(invalid_response["comparison"]["tokens"]["missing"], ["世", "界"])
            summary_path = Path(result["reports"]["summary_tsv"])
            detail_path = Path(result["reports"]["phrase_comparison_tsv"])
            self.assertTrue(summary_path.is_file())
            self.assertTrue(detail_path.is_file())
            with summary_path.open(encoding="utf-8", newline="") as stream:
                summary_rows = list(csv.DictReader(stream, delimiter="\t"))
            self.assertEqual(summary_rows[0]["name"], "FINAL")
            self.assertEqual(summary_rows[0]["best_model"], "True")
            self.assertEqual(summary_rows[0]["format_failures"], "1")
            self.assertEqual(summary_rows[0]["tokens_errors"], "2")


class DiscoverModelsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.pdf_text_patch = patch(
            "src.app_experimento.experimento.extract_pdf_text",
            return_value="测试文档",
        )
        self.pdf_text_patch.start()
        self.addCleanup(self.pdf_text_patch.stop)

    def test_character_overlap_score_is_f1_not_recall_only(self) -> None:
        self.assertAlmostEqual(score_character_overlap("你好", "你好吗"), 0.8)
        self.assertEqual(score_character_overlap("你好", "abc"), 0.0)

    def test_extract_pdf_text_uses_pdftotext_and_returns_document(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "document.pdf"
            pdf_path.write_bytes(b"%PDF")
            completed = subprocess.CompletedProcess(
                args=["pdftotext"],
                returncode=0,
                stdout="测试内容\n",
                stderr="",
            )
            with (
                patch("src.app_experimento.experimento.shutil.which", return_value="/usr/bin/pdftotext"),
                patch("src.app_experimento.experimento.subprocess.run", return_value=completed) as run,
            ):
                self.assertEqual(extract_pdf_text(pdf_path), "测试内容")

            self.assertEqual(run.call_args.args[0], ["/usr/bin/pdftotext", "-layout", str(pdf_path), "-"])

    def test_extract_pdf_text_reports_missing_tool_and_empty_content(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "document.pdf"
            pdf_path.write_bytes(b"%PDF")
            with (
                patch("src.app_experimento.experimento.shutil.which", return_value=None),
                self.assertRaisesRegex(FileNotFoundError, "pdftotext"),
            ):
                extract_pdf_text(pdf_path)

            with (
                patch("src.app_experimento.experimento.shutil.which", return_value="/usr/bin/pdftotext"),
                patch(
                    "src.app_experimento.experimento.subprocess.run",
                    return_value=subprocess.CompletedProcess(
                        args=["pdftotext"], returncode=0, stdout="", stderr=""
                    ),
                ),
                self.assertRaisesRegex(ValueError, "Nenhum texto extraível"),
            ):
                extract_pdf_text(pdf_path)

    def test_final_test_prompt_requests_grounded_answers_and_discloses_missing_images(self) -> None:
        prompt = build_final_test_prompt("题目内容")

        self.assertIn("逐题", prompt)
        self.assertIn("图片", prompt)
        self.assertIn("不要猜测", prompt)
        self.assertIn("题目内容", prompt)

    def test_load_phrases_limits_results_and_rejects_short_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            phrases_path = Path(temp_dir) / "phrases.json"
            phrases_path.write_text(json.dumps(["你好", "世界", "中国"]), encoding="utf-8")

            self.assertEqual(load_phrases(phrases_path, count=2), ["你好", "世界"])
            with self.assertRaisesRegex(ValueError, "pelo menos 4 frases"):
                load_phrases(phrases_path, count=4)

    def test_run_ollama_scores_chinese_overlap_and_reports_failure(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["ollama", "run"],
            returncode=1,
            stdout=" 你好吗 \n",
            stderr="model failed",
        )
        with patch("src.app_experimento.experimento.subprocess.run", return_value=completed) as run:
            result = run_ollama("test-model", "你好", timeout=15)

        self.assertEqual(result["response"], "你好吗")
        self.assertEqual(result["stderr"], "model failed")
        self.assertEqual(result["return_code"], 1)
        self.assertFalse(result["ok"])
        self.assertEqual(result["recognized_characters"], ["你", "好"])
        self.assertAlmostEqual(result["precision"], 2 / 3, places=4)
        self.assertEqual(result["recall"], 1.0)
        self.assertEqual(result["f1"], 0.8)
        run.assert_called_once()
        self.assertEqual(run.call_args.kwargs["timeout"], 15)

    def test_run_ollama_handles_response_without_chinese_characters(self) -> None:
        completed = subprocess.CompletedProcess(
            args=["ollama", "run"],
            returncode=0,
            stdout="No Chinese characters",
            stderr="",
        )
        with patch("src.app_experimento.experimento.subprocess.run", return_value=completed):
            result = run_ollama("test-model", "你好", timeout=15)

        self.assertTrue(result["ok"])
        self.assertEqual(result["score"], 0.0)
        self.assertEqual(result["precision"], 0.0)
        self.assertEqual(result["recall"], 0.0)

    def test_resolve_trained_model_supports_legacy_manifest_and_bin_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            adapter = root / "adapter"
            adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.bin").write_bytes(b"weights")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "training": {
                            "status": "trained",
                            "artifact_type": "peft_adapter",
                            "output_dir": str(adapter),
                            "method": "lora",
                            "precision": "fp32",
                            "config": {"base_model": "local/base"},
                        }
                    }
                ),
                encoding="utf-8",
            )

            resolved = _resolve_trained_model(root, manifest)

            self.assertEqual(
                resolved,
                {
                    "adapter_dir": str(adapter.resolve()),
                    "base_model": "local/base",
                    "method": "lora",
                    "precision": "fp32",
                },
            )

    def test_resolve_trained_model_handles_untrained_and_invalid_manifests(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            absent = root / "absent.json"
            self.assertIsNone(_resolve_trained_model(root, absent))

            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"training": {"status": "not_trained"}}), encoding="utf-8")
            self.assertIsNone(_resolve_trained_model(root, manifest))

            manifest.write_text(json.dumps({"trained_model": {"base_model": "local/base"}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Metadados do adaptador incompletos"):
                _resolve_trained_model(root, manifest)

    def test_resolve_trained_model_reports_missing_adapter_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            adapter = root / "adapter"
            adapter.mkdir()
            manifest = root / "manifest.json"
            valid_metadata = {
                "adapter_dir": str(adapter),
                "base_model": "local/base",
                "method": "lora",
                "precision": "fp32",
            }
            manifest.write_text(json.dumps({"trained_model": valid_metadata}), encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "adapter_config.json"):
                _resolve_trained_model(root, manifest)

            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "Pesos do adaptador"):
                _resolve_trained_model(root, manifest)

    def test_transformers_adapter_runner_loads_and_runs_lora_on_cpu(self) -> None:
        torch_module = ModuleType("torch")
        torch_module.cuda = SimpleNamespace(is_available=Mock(return_value=False))
        torch_module.float32 = "float32"
        torch_module.inference_mode = Mock(return_value=nullcontext())

        tokenizer = Mock()
        tokenizer.chat_template = "available"
        tokenizer.pad_token = None
        tokenizer.eos_token = "eos"
        tokenizer.pad_token_id = 7
        tokenizer.apply_chat_template.return_value = "templated prompt"

        class InputIds:
            shape = (1, 3)

            def to(self, device: str):
                self.device = device
                return self

        tokenizer.return_value = {"input_ids": InputIds()}
        tokenizer.decode.return_value = " 你好吗 "

        base_model = Mock()
        adapter_model = Mock()
        adapter_model.device = "cpu"
        # The generated sequence must support the prompt-slice operation.
        class GeneratedSequence:
            def __getitem__(self, item):
                return "new tokens"

        adapter_model.generate.return_value = [GeneratedSequence()]
        peft_module = ModuleType("peft")
        peft_module.PeftModel = Mock()
        peft_module.PeftModel.from_pretrained.return_value = adapter_model
        transformers_module = ModuleType("transformers")
        transformers_module.AutoTokenizer = Mock()
        transformers_module.AutoTokenizer.from_pretrained.return_value = tokenizer
        transformers_module.AutoModelForCausalLM = Mock()
        transformers_module.AutoModelForCausalLM.from_pretrained.return_value = base_model

        trained_model = {
            "method": "lora",
            "precision": "fp32",
            "base_model": "local/base",
            "adapter_dir": "/models/adapter",
        }
        with patch.dict(
            sys.modules,
            {"torch": torch_module, "peft": peft_module, "transformers": transformers_module},
        ):
            runner = TransformersAdapterRunner(trained_model)
            result = runner.run("你好")

        tokenizer.pad_token = "eos"
        tokenizer.apply_chat_template.assert_called_once()
        transformers_module.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            "local/base", torch_dtype="float32"
        )
        peft_module.PeftModel.from_pretrained.assert_called_once_with(base_model, "/models/adapter")
        adapter_model.eval.assert_called_once()
        adapter_model.generate.assert_called_once_with(
            input_ids=tokenizer.return_value["input_ids"],
            max_new_tokens=256,
            do_sample=False,
            pad_token_id=7,
        )
        self.assertEqual(result["response"], "你好吗")
        self.assertEqual(result["recognized_characters"], ["你", "好"])
        self.assertEqual(result["score"], 0.8)

    def test_transformers_adapter_runner_rejects_unsupported_method_and_cpu_qlora(self) -> None:
        torch_module = ModuleType("torch")
        torch_module.cuda = SimpleNamespace(is_available=Mock(return_value=False))
        torch_module.float32 = "float32"
        peft_module = ModuleType("peft")
        peft_module.PeftModel = Mock()
        transformers_module = ModuleType("transformers")
        transformers_module.AutoTokenizer = Mock()
        transformers_module.AutoModelForCausalLM = Mock()

        with patch.dict(
            sys.modules,
            {"torch": torch_module, "peft": peft_module, "transformers": transformers_module},
        ):
            with self.assertRaisesRegex(ValueError, "não suportado"):
                TransformersAdapterRunner({"method": "other", "precision": "fp32"})
            with self.assertRaisesRegex(RuntimeError, "requer uma GPU CUDA"):
                TransformersAdapterRunner({"method": "qlora", "precision": "fp32"})

    def test_simulate_runs_ollama_and_writes_all_reports(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "models"
            modelfile = model_root / "final" / "FINAL" / "Modelfile.FINAL"
            modelfile.parent.mkdir(parents=True)
            modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = root / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")

            created = subprocess.CompletedProcess(
                args=["ollama", "create"],
                returncode=0,
                stdout="created",
                stderr="",
            )
            generated = subprocess.CompletedProcess(
                args=["ollama", "run"],
                returncode=0,
                stdout="你好",
                stderr="",
            )
            output_dir = root / "simulations"
            with patch(
                "src.app_experimento.experimento.subprocess.run",
                side_effect=[created, generated],
            ) as run:
                with patch(
                    "src.app_experimento.experimento.run_ollama_prompt",
                    side_effect=[
                        {
                            "response": "你好",
                            "stderr": "",
                            "return_code": 0,
                            "started_at": "2026-11-07T12:00:00+00:00",
                            "completed_at": "2026-11-07T12:00:01+00:00",
                            "ok": True,
                        },
                        {
                            "response": "文档分析",
                            "stderr": "",
                            "return_code": 0,
                            "started_at": "2026-11-07T12:00:00+00:00",
                            "completed_at": "2026-11-07T12:00:01+00:00",
                            "ok": True,
                        },
                    ],
                ) as final_run:
                    result = simulate(
                        model_root=model_root,
                        output_dir=output_dir,
                        phrases_path=phrases_path,
                        count=1,
                        final_test_output_dir=root / "final_test",
                    )

            self.assertEqual(run.call_count, 1)
            self.assertEqual(final_run.call_count, 2)
            self.assertIn("测试文档", final_run.call_args_list[-1].args[1])
            self.assertEqual(result["best_model"], "FINAL")
            self.assertEqual(result["models"][0]["average_score"], 1.0)
            self.assertTrue(Path(result["run_dir"], "manifest.json").is_file())
            self.assertTrue(Path(result["run_dir"], "summary.txt").is_file())
            self.assertTrue((output_dir / "latest.json").is_file())
            self.assertTrue((output_dir / "comparison_summary.txt").is_file())
            self.assertEqual(len(list(output_dir.glob("20*.json"))), 1)
            final_test_dir = Path(result["final_test_dir"])
            self.assertEqual(
                json.loads((final_test_dir / "FINAL.json").read_text(encoding="utf-8"))["response"],
                "文档分析",
            )
            self.assertIn("文档分析", (final_test_dir / "FINAL.md").read_text(encoding="utf-8"))
            self.assertTrue((final_test_dir / "manifest.json").is_file())

    def test_simulate_runs_trained_adapter_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "models"
            adapter = model_root / "snapshots" / "dt1_snapshot" / "adapter"
            adapter.mkdir(parents=True)
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            model_dir = adapter.parent
            (model_dir / "Modelfile.dt1.snapshot").write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_dir / "dt1_snapshot_manifest.json").write_text(
                json.dumps(
                    {
                        "trained_model": {
                            "adapter_dir": str(adapter),
                            "base_model": "local/base",
                            "method": "lora",
                            "precision": "fp32",
                        }
                    }
                ),
                encoding="utf-8",
            )
            phrases_path = root / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")
            runner = Mock()
            runner.run.return_value = {
                "phrase": "你好",
                "response": "你好",
                "score": 1.0,
                "precision": 1.0,
                "recall": 1.0,
                "return_code": 0,
                "ok": True,
                "recognized_characters": ["你", "好"],
            }
            runner.run_document.return_value = {
                "response": "文档分析",
                "stderr": "",
                "return_code": 0,
                "started_at": "2026-11-07T12:00:00+00:00",
                "completed_at": "2026-11-07T12:00:01+00:00",
                "ok": True,
            }

            with patch(
                "src.app_experimento.experimento.TransformersAdapterRunner",
                return_value=runner,
            ) as load_runner:
                result = simulate(
                    model_root=model_root,
                    output_dir=root / "simulations",
                    phrases_path=phrases_path,
                    count=1,
                    final_test_output_dir=root / "final_test",
                )

            load_runner.assert_called_once()
            runner.run.assert_called_once_with("你好")
            runner.run_document.assert_called_once_with("测试文档")
            self.assertEqual(result["models"][0]["backend"], "transformers_peft")

    def test_transformers_adapter_runner_runs_qlora_without_chat_template(self) -> None:
        torch_module = ModuleType("torch")
        torch_module.cuda = SimpleNamespace(
            is_available=Mock(return_value=True),
            is_bf16_supported=Mock(return_value=True),
        )
        torch_module.float32 = "float32"
        torch_module.float16 = "float16"
        torch_module.bfloat16 = "bfloat16"
        torch_module.inference_mode = Mock(return_value=nullcontext())

        class InputIds:
            shape = (1, 2)

            def to(self, device: str):
                return self

        class GeneratedSequence:
            def __getitem__(self, item):
                return "generated tokens"

        tokenizer = Mock(
            chat_template=None,
            pad_token="pad",
            pad_token_id=0,
        )
        tokenizer.return_value = {"input_ids": InputIds()}
        tokenizer.decode.return_value = " 你好 "
        model = Mock(device=None)
        model.generate.return_value = [GeneratedSequence()]
        peft_module = ModuleType("peft")
        peft_module.PeftModel = Mock()
        peft_module.PeftModel.from_pretrained.return_value = model
        transformers_module = ModuleType("transformers")
        transformers_module.AutoTokenizer = Mock()
        transformers_module.AutoTokenizer.from_pretrained.return_value = tokenizer
        transformers_module.AutoModelForCausalLM = Mock()
        transformers_module.AutoModelForCausalLM.from_pretrained.return_value = Mock()
        transformers_module.BitsAndBytesConfig = Mock(return_value="4bit-config")
        trained_model = {
            "method": "qlora",
            "precision": "bf16",
            "base_model": "local/base",
            "adapter_dir": "/models/adapter",
        }

        with patch.dict(
            sys.modules,
            {
                "torch": torch_module,
                "peft": peft_module,
                "transformers": transformers_module,
                "bitsandbytes": ModuleType("bitsandbytes"),
            },
        ):
            runner = TransformersAdapterRunner(trained_model)
            result = runner.run("你好")

        transformers_module.BitsAndBytesConfig.assert_called_once_with(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype="bfloat16",
        )
        transformers_module.AutoModelForCausalLM.from_pretrained.assert_called_once()
        self.assertEqual(result["response"], "你好")
        self.assertEqual(result["score"], 1.0)

    def test_transformers_adapter_runner_rejects_unsupported_bf16(self) -> None:
        torch_module = ModuleType("torch")
        torch_module.cuda = SimpleNamespace(
            is_available=Mock(return_value=True),
            is_bf16_supported=Mock(return_value=False),
        )
        torch_module.float32 = "float32"
        torch_module.float16 = "float16"
        torch_module.bfloat16 = "bfloat16"
        with patch.dict(
            sys.modules,
            {
                "torch": torch_module,
                "peft": SimpleNamespace(PeftModel=Mock()),
                "transformers": SimpleNamespace(
                    AutoTokenizer=Mock(),
                    AutoModelForCausalLM=Mock(),
                ),
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "não oferece suporte a bfloat16"):
                TransformersAdapterRunner(
                    {
                        "method": "lora",
                        "precision": "bf16",
                        "base_model": "local/base",
                        "adapter_dir": "/models/adapter",
                    }
                )

    def test_discover_numbered_and_legacy_release_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            numbered_release = model_root / "releases" / "RELEASE_1" / "Modelfile.RELEASE_1"
            numbered_release.parent.mkdir(parents=True)
            numbered_release.write_text("FROM llama3:8b\n", encoding="utf-8")
            legacy_release = model_root / "release" / "Modelfile.release"
            legacy_release.parent.mkdir(parents=True)
            legacy_release.write_text("FROM llama3:8b\n", encoding="utf-8")

            self.assertEqual(
                [model["name"] for model in discover_models(model_root)],
                ["RELEASE_1"],
            )

            numbered_release.unlink()
            self.assertEqual(
                [model["name"] for model in discover_models(model_root)],
                ["release"],
            )

    def test_discover_rejects_invalid_catalog_model_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            (model_root / "ia_llama_models.txt").write_text("unexpected\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Nome de modelo invalido"):
                discover_models(model_root)

    def test_published_ollama_tags_take_precedence_over_peft_adapter_backend(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir) / "models"
            entries = (
                ("snapshots/dt1_snapshot/Modelfile.dt1.snapshot", "snapshots/dt1_snapshot/dt1_snapshot_manifest.json", "model:dt1"),
                ("releases/RELEASE_1/Modelfile.RELEASE_1", "releases/RELEASE_1/RELEASE_1_manifest.json", "model:release_1"),
                ("final/FINAL/Modelfile.FINAL", "final/FINAL/FINAL_manifest.json", "model:final"),
            )
            for modelfile_relative, manifest_relative, tag in entries:
                modelfile = model_root / modelfile_relative
                modelfile.parent.mkdir(parents=True, exist_ok=True)
                modelfile.write_text("FROM model:dt1\n", encoding="utf-8")
                (model_root / manifest_relative).write_text(
                    json.dumps(
                        {
                            "ollama_model": tag,
                            "trained_model": {
                                "adapter_dir": "/not-needed/when-published",
                                "base_model": "local/base",
                                "method": "lora",
                                "precision": "fp32",
                            },
                        }
                    ),
                    encoding="utf-8",
                )
            (model_root / "ia_llama_models.txt").write_text(
                "dt1_snapshot\nRELEASE_1\nFINAL\n",
                encoding="utf-8",
            )

            models = discover_models(model_root)

            self.assertEqual(
                [(model["name"], model["backend"], model["ollama_model"]) for model in models],
                [
                    ("dt1_snapshot", "ollama", "model:dt1"),
                    ("RELEASE_1", "ollama", "model:release_1"),
                    ("FINAL", "ollama", "model:final"),
                ],
            )

    def test_simulation_uses_registered_ollama_tag_without_recreating_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "models"
            final_dir = model_root / "final" / "FINAL"
            final_dir.mkdir(parents=True)
            (final_dir / "Modelfile.FINAL").write_text("FROM model:release_1\n", encoding="utf-8")
            (final_dir / "FINAL_manifest.json").write_text(
                json.dumps({"ollama_model": "model:final"}),
                encoding="utf-8",
            )
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = root / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")
            output_dir = root / "simulations"

            with (
                patch(
                    "src.app_experimento.experimento.run_ollama",
                    return_value={
                        "phrase": "你好",
                        "response": "你好",
                        "score": 1.0,
                        "precision": 1.0,
                        "recall": 1.0,
                    },
                ) as run_ollama,
                patch(
                    "src.app_experimento.experimento.run_ollama_prompt",
                    return_value={
                        "response": "文档分析",
                        "stderr": "",
                        "return_code": 0,
                        "started_at": "2026-11-07T12:00:00+00:00",
                        "completed_at": "2026-11-07T12:00:01+00:00",
                        "ok": True,
                    },
                ) as final_run,
                patch("src.app_experimento.experimento.subprocess.run") as ollama_create,
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=output_dir,
                    phrases_path=phrases_path,
                    count=1,
                    final_test_output_dir=root / "final_test",
                )

            run_ollama.assert_called_once()
            self.assertEqual(run_ollama.call_args.args[0], "model:final")
            final_run.assert_called_once()
            ollama_create.assert_not_called()
            self.assertEqual(result["models"][0]["backend"], "ollama")

    def test_discover_resolves_relative_peft_adapters_for_release_and_final(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir) / "models"
            release_dir = model_root / "releases" / "RELEASE_1"
            final_dir = model_root / "final" / "FINAL"
            legacy_release_dir = model_root / "release"
            for directory in (release_dir, final_dir, legacy_release_dir):
                directory.mkdir(parents=True)
            for directory in (release_dir, final_dir, legacy_release_dir):
                adapter = directory / "adapter"
                adapter.mkdir()
                (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
                (adapter / "adapter_model.safetensors").write_bytes(b"weights")

            (release_dir / "Modelfile.RELEASE_1").write_text("FROM base\n", encoding="utf-8")
            (release_dir / "RELEASE_1_manifest.json").write_text(
                json.dumps(
                    {
                        "trained_model": {
                            "adapter_dir": "adapter",
                            "base_model": "local/base",
                            "method": "lora",
                            "precision": "fp32",
                        }
                    }
                ),
                encoding="utf-8",
            )
            (final_dir / "Modelfile.FINAL").write_text("FROM base\n", encoding="utf-8")
            (final_dir / "FINAL_manifest.json").write_text(
                json.dumps(
                    {
                        "trained_model": {
                            "adapter_dir": str(final_dir / "adapter"),
                            "base_model": "local/base",
                            "method": "qlora",
                            "precision": "bf16",
                        }
                    }
                ),
                encoding="utf-8",
            )
            (legacy_release_dir / "Modelfile.release").write_text("FROM base\n", encoding="utf-8")
            (legacy_release_dir / "release_manifest.json").write_text(
                json.dumps(
                    {
                        "trained_model": {
                            "adapter_dir": str(legacy_release_dir / "adapter"),
                            "base_model": "local/base",
                            "method": "lora",
                            "precision": "fp32",
                        }
                    }
                ),
                encoding="utf-8",
            )

            initial = discover_models(model_root)
            self.assertEqual(
                [(model["name"], model["backend"]) for model in initial],
                [("RELEASE_1", "transformers_peft"), ("FINAL", "transformers_peft")],
            )
            (release_dir / "Modelfile.RELEASE_1").unlink()
            fallback = discover_models(model_root)
            self.assertEqual(
                [(model["name"], model["backend"]) for model in fallback],
                [("FINAL", "transformers_peft"), ("release", "transformers_peft")],
            )

    def test_transformers_adapter_runner_reports_missing_optional_dependencies(self) -> None:
        with patch.dict("sys.modules", {"torch": None, "peft": None, "transformers": None}):
            with self.assertRaisesRegex(RuntimeError, "requer torch, transformers e peft"):
                TransformersAdapterRunner(
                    {
                        "method": "lora",
                        "precision": "fp32",
                        "base_model": "local/base",
                        "adapter_dir": "/models/adapter",
                    }
                )

        torch_module = ModuleType("torch")
        torch_module.cuda = SimpleNamespace(
            is_available=Mock(return_value=True),
            is_bf16_supported=Mock(return_value=True),
        )
        torch_module.float32 = "float32"
        torch_module.float16 = "float16"
        torch_module.bfloat16 = "bfloat16"
        with patch.dict(
            sys.modules,
            {
                "torch": torch_module,
                "peft": SimpleNamespace(PeftModel=Mock()),
                "transformers": SimpleNamespace(
                    AutoTokenizer=Mock(),
                    AutoModelForCausalLM=Mock(),
                    BitsAndBytesConfig=Mock(),
                ),
                "bitsandbytes": None,
            },
        ):
            with self.assertRaisesRegex(RuntimeError, "requer bitsandbytes"):
                TransformersAdapterRunner(
                    {
                        "method": "qlora",
                        "precision": "fp32",
                        "base_model": "local/base",
                        "adapter_dir": "/models/adapter",
                    }
                )

    def test_simulate_reports_failed_ollama_model_creation(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_root = root / "models"
            modelfile = model_root / "final" / "FINAL" / "Modelfile.FINAL"
            modelfile.parent.mkdir(parents=True)
            modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = root / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")
            failed_create = subprocess.CompletedProcess(
                args=["ollama", "create"],
                returncode=1,
                stdout="",
                stderr="modelfile error",
            )

            with patch(
                "src.app_experimento.experimento.subprocess.run",
                return_value=failed_create,
            ):
                with self.assertRaisesRegex(RuntimeError, "Falha ao criar FINAL: modelfile error"):
                    simulate(
                        model_root=model_root,
                        output_dir=root / "simulations",
                        phrases_path=phrases_path,
                        count=1,
                    )

    def test_simulate_rejects_empty_model_catalog(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            with self.assertRaisesRegex(FileNotFoundError, "Nenhum snapshot/release"):
                simulate(model_root=root, output_dir=root / "out", phrases_path=root / "missing.json")

    def test_cli_runs_simulation_and_prints_json_result(self) -> None:
        result = {"run_dir": "run", "best_model": "FINAL"}
        stdout = io.StringIO()
        with (
            patch(
                "sys.argv",
                [
                    "simulation",
                    "--training-model-dir",
                    "models",
                    "--output-dir",
                    "results",
                    "--phrases",
                    "phrases.json",
                    "--count",
                    "5",
                    "--timeout",
                    "20",
                    "--threshold",
                    "0.75",
                    "--legacy",
                ],
            ),
            patch("src.app_experimento.experimento.simulate", return_value=result) as run,
            patch("src.app_experimento.experimento.print_summary") as print_summary,
            redirect_stdout(stdout),
        ):
            main()

        run.assert_called_once_with(
            Path("models"),
            Path("results"),
            Path("phrases.json"),
            5,
            20,
            0.75,
            DEFAULT_FINAL_TEST_PDF,
            DEFAULT_FINAL_TEST_OUTPUT,
        )
        print_summary.assert_called_once_with(result)
        self.assertIn('"best_model": "FINAL"', stdout.getvalue())

    def test_cli_rejects_threshold_outside_unit_interval(self) -> None:
        with patch("sys.argv", ["simulation", "--threshold", "1.5"]):
            with self.assertRaises(SystemExit) as error:
                main()

        self.assertEqual(error.exception.code, 2)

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

    def test_catalog_discovery_limits_snapshots_to_dt1_through_dt3(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            catalog_names = [
                "dt1_snapshot",
                "dt2_snapshot",
                "dt3_snapshot",
                "dt4_snapshot",
                "dt5_snapshot",
                "parquet_01_snapshot",
                "RELEASE_1",
                "FINAL",
            ]
            for name in catalog_names:
                if name == "FINAL":
                    modelfile = model_root / "final" / "FINAL" / "Modelfile.FINAL"
                elif name.startswith("RELEASE_"):
                    modelfile = model_root / "releases" / name / f"Modelfile.{name}"
                else:
                    round_name = name.removesuffix("_snapshot")
                    modelfile = (
                        model_root
                        / "snapshots"
                        / name
                        / f"Modelfile.{round_name}.snapshot"
                    )
                modelfile.parent.mkdir(parents=True, exist_ok=True)
                modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text(
                "\n".join(catalog_names),
                encoding="utf-8",
            )

            models = discover_models(model_root)

            self.assertEqual(
                [model["name"] for model in models],
                ["dt1_snapshot", "dt2_snapshot", "dt3_snapshot", "RELEASE_1", "FINAL"],
            )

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

    def test_legacy_discovery_limits_snapshots_to_dt1_through_dt3(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_root = Path(temp_dir)
            for round_name in ("dt1", "dt2", "dt3", "dt4", "dt5", "parquet_01"):
                modelfile = (
                    model_root
                    / "snapshots"
                    / f"{round_name}_snapshot"
                    / f"Modelfile.{round_name}.snapshot"
                )
                modelfile.parent.mkdir(parents=True, exist_ok=True)
                modelfile.write_text("FROM llama3:8b\n", encoding="utf-8")

            models = discover_models(model_root)

            self.assertEqual(
                [model["name"] for model in models],
                ["dt1_snapshot", "dt2_snapshot", "dt3_snapshot"],
            )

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
            fake_runner.run_document.return_value = {
                "response": "文档分析",
                "stderr": "",
                "return_code": 0,
                "started_at": "2026-11-07T12:00:00+00:00",
                "completed_at": "2026-11-07T12:00:01+00:00",
                "ok": True,
            }

            with (
                patch("src.app_experimento.experimento.TransformersAdapterRunner", return_value=fake_runner) as runner,
                patch("src.app_experimento.experimento.subprocess.run") as ollama_create,
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=base_dir / "simulations",
                    phrases_path=phrases_path,
                    count=1,
                    final_test_output_dir=base_dir / "final_test",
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
                patch("src.app_experimento.experimento.subprocess.run", return_value=ollama_result),
                patch("src.app_experimento.experimento.run_ollama", return_value=phrase_result),
                patch(
                    "src.app_experimento.experimento.run_ollama_prompt",
                    return_value={
                        "response": "文档分析",
                        "stderr": "",
                        "return_code": 0,
                        "started_at": "2026-11-07T12:00:00+00:00",
                        "completed_at": "2026-11-07T12:00:01+00:00",
                        "ok": True,
                    },
                ),
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=output_dir,
                    phrases_path=phrases_path,
                    count=2,
                    timeout=30,
                    threshold=0.7,
                    final_test_output_dir=base_dir / "final_test",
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

    def test_simulate_executes_professor_prompt_at_start(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_root = base_dir / "models"
            final_dir = model_root / "final" / "FINAL"
            final_dir.mkdir(parents=True)
            (final_dir / "Modelfile.FINAL").write_text("FROM model:release_1\n", encoding="utf-8")
            (final_dir / "FINAL_manifest.json").write_text(
                json.dumps({"ollama_model": "model:final"}),
                encoding="utf-8",
            )
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = base_dir / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")
            prof_prompt_file = base_dir / "prof_prompt.txt"
            prof_prompt_file.write_text("Test Prompt Professor Content", encoding="utf-8")

            call_log: list[tuple[str, str]] = []

            def mock_run_ollama_prompt(tag: str, prompt: str, timeout: int):
                call_log.append((tag, prompt))
                return {
                    "response": f"Response for: {prompt[:15]}",
                    "stderr": "",
                    "return_code": 0,
                    "started_at": "2026-11-24T12:00:00+00:00",
                    "completed_at": "2026-11-24T12:00:01+00:00",
                    "ok": True,
                }

            with (
                patch("src.app_experimento.experimento.run_ollama", return_value={
                    "phrase": "你好",
                    "response": "你好",
                    "score": 1.0,
                    "precision": 1.0,
                    "recall": 1.0,
                }),
                patch("src.app_experimento.experimento.run_ollama_prompt", side_effect=mock_run_ollama_prompt),
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=base_dir / "simulations",
                    phrases_path=phrases_path,
                    count=1,
                    final_test_output_dir=base_dir / "final_test",
                    professor_prompt_path=prof_prompt_file,
                    professor_test_output_dir=base_dir / "professor_test",
                )

            # O prompt do professor deve ter sido chamado primeiro (no início)
            self.assertEqual(len(call_log), 2)
            self.assertEqual(call_log[0][1], "Test Prompt Professor Content")
            self.assertIn("测试文档", call_log[1][1])
            self.assertIsNotNone(result["professor_test_dir"])
            prof_output_dir = Path(result["professor_test_dir"])
            self.assertTrue((prof_output_dir / "FINAL.md").is_file())
            self.assertTrue((prof_output_dir / "FINAL.json").is_file())
            self.assertTrue((prof_output_dir / "manifest.json").is_file())

    def test_simulate_only_professor_prompt_skips_phrases_and_pdf_for_target_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_root = base_dir / "models"
            for rel, tag in (
                ("snapshots/dt1_snapshot/Modelfile.dt1.snapshot", "model:dt1"),
                ("final/FINAL/Modelfile.FINAL", "model:final"),
            ):
                mf = model_root / rel
                mf.parent.mkdir(parents=True, exist_ok=True)
                mf.write_text("FROM llama3:8b\n", encoding="utf-8")
                manifest_name = "dt1_snapshot_manifest.json" if "dt1" in rel else "FINAL_manifest.json"
                (mf.parent / manifest_name).write_text(json.dumps({"ollama_model": tag}), encoding="utf-8")
            (model_root / "ia_llama_models.txt").write_text("dt1_snapshot\nFINAL\n", encoding="utf-8")
            prof_prompt_file = base_dir / "prof_prompt.txt"
            prof_prompt_file.write_text("SWWC-BNF test prompt", encoding="utf-8")

            with (
                patch("src.app_experimento.experimento.run_ollama") as run_phrase,
                patch("src.app_experimento.experimento.extract_pdf_text") as extract_pdf,
                patch(
                    "src.app_experimento.experimento.run_ollama_prompt",
                    return_value={
                        "response": "TRY/<找, 不>",
                        "stderr": "",
                        "return_code": 0,
                        "started_at": "2026-11-24T12:00:00+00:00",
                        "completed_at": "2026-11-24T12:00:01+00:00",
                        "ok": True,
                    },
                ) as run_prompt,
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=base_dir / "simulations",
                    phrases_path=base_dir / "missing_phrases.json",
                    final_test_pdf=base_dir / "missing.pdf",
                    final_test_output_dir=base_dir / "final_test",
                    professor_prompt_path=prof_prompt_file,
                    professor_test_output_dir=base_dir / "professor_test",
                    include_baseline=False,
                    target_model="FINAL",
                    only_professor_prompt=True,
                )

            run_phrase.assert_not_called()
            extract_pdf.assert_not_called()
            run_prompt.assert_called_once_with("model:final", "SWWC-BNF test prompt", 300)
            self.assertEqual(result["model_count"], 1)
            self.assertEqual(result["phrase_count"], 0)
            self.assertIsNone(result["final_test_dir"])
            prof_output_dir = Path(result["professor_test_dir"])
            self.assertTrue((prof_output_dir / "FINAL.md").is_file())
            self.assertFalse((prof_output_dir / "dt1_snapshot.md").exists())

    def test_simulate_only_phrases_skips_professor_prompt_and_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_root = base_dir / "models"
            mf = model_root / "final" / "FINAL" / "Modelfile.FINAL"
            mf.parent.mkdir(parents=True, exist_ok=True)
            mf.write_text("FROM llama3:8b\n", encoding="utf-8")
            (mf.parent / "FINAL_manifest.json").write_text(
                json.dumps({"ollama_model": "model:final"}), encoding="utf-8"
            )
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = base_dir / "phrases.json"
            phrases_path.write_text(json.dumps(["中国人民追求幸福", "中国人民建设社会"]), encoding="utf-8")

            with (
                patch(
                    "src.app_experimento.experimento.run_ollama",
                    return_value={
                        "phrase": "中国人民追求幸福",
                        "response": "O povo chinês busca a felicidade (中国人民追求幸福)",
                        "stderr": "",
                        "return_code": 0,
                        "started_at": "2026-11-24T12:00:00+00:00",
                        "completed_at": "2026-11-24T12:00:01+00:00",
                        "ok": True,
                        "score": 1.0,
                        "precision": 1.0,
                        "recall": 1.0,
                        "recognized_characters": list("中国人民追求幸福"),
                    },
                ) as run_phrase,
                patch("src.app_experimento.experimento.run_ollama_prompt") as run_prompt,
                patch("src.app_experimento.experimento.extract_pdf_text") as extract_pdf,
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=base_dir / "simulations",
                    phrases_path=phrases_path,
                    count=2,
                    final_test_pdf=base_dir / "missing.pdf",
                    professor_prompt_path=base_dir / "missing_prof.txt",
                    include_baseline=False,
                    target_model="FINAL",
                    only_phrases=True,
                )

            self.assertEqual(run_phrase.call_count, 2)
            run_prompt.assert_not_called()
            extract_pdf.assert_not_called()
            self.assertEqual(result["phrase_count"], 2)
            self.assertIsNone(result["final_test_dir"])
            self.assertIsNone(result["professor_test_dir"])

    def test_score_strips_verbatim_sentence_echo_without_database_lookup(self) -> None:
        phrase = "中国人民追求幸福"
        only_echo = 'A frase "中国人民追求幸福" pode ser traduzida como "O povo chinês busca a felicidade".'
        partial_decomposition = 'A frase "中国人民追求幸福" destaca a palavra "发展"? Não, destaca "幸福" e "人民".'
        full_decomposition = (
            'A frase "中国人民追求幸福" divide-se em "中国" (China), "人民" (povo), '
            '"追求" (buscar) e "幸福" (felicidade).'
        )

        self.assertEqual(score_character_overlap(phrase, only_echo), 0.0)
        self.assertEqual(score_character_overlap(phrase, full_decomposition), 1.0)
        self.assertGreater(score_character_overlap(phrase, partial_decomposition), 0.0)
        self.assertLess(score_character_overlap(phrase, partial_decomposition), 1.0)

    def test_best_model_tiebreaker_prefers_final_over_baseline_on_equal_score(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            base_dir = Path(temp_dir)
            model_root = base_dir / "models"
            mf = model_root / "final" / "FINAL" / "Modelfile.FINAL"
            mf.parent.mkdir(parents=True, exist_ok=True)
            mf.write_text("FROM llama3:8b\n", encoding="utf-8")
            (mf.parent / "FINAL_manifest.json").write_text(
                json.dumps({"ollama_model": "model:final"}), encoding="utf-8"
            )
            (model_root / "ia_llama_models.txt").write_text("FINAL\n", encoding="utf-8")
            phrases_path = base_dir / "phrases.json"
            phrases_path.write_text(json.dumps(["你好"]), encoding="utf-8")

            with (
                patch("src.app_experimento.experimento.validate_ollama_model", return_value=True),
                patch(
                    "src.app_experimento.experimento.run_ollama",
                    return_value={
                        "phrase": "你好",
                        "response": "你好",
                        "stderr": "",
                        "return_code": 0,
                        "started_at": "2026-11-25T12:00:00+00:00",
                        "completed_at": "2026-11-25T12:00:01+00:00",
                        "ok": True,
                        "score": 1.0,
                        "precision": 1.0,
                        "recall": 1.0,
                        "f1": 1.0,
                        "recognized_characters": ["你", "好"],
                    },
                ),
            ):
                result = simulate(
                    model_root=model_root,
                    output_dir=base_dir / "simulations",
                    phrases_path=phrases_path,
                    count=1,
                    include_baseline=True,
                    only_phrases=True,
                )

            self.assertEqual([m["name"] for m in result["models"]], ["BASELINE_LLAMA3_9B", "FINAL"])
            self.assertEqual(result["best_model"], "FINAL")


class P11P12DatasetTests(unittest.TestCase):
    def test_embedded_dataset_extracts_and_passes_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            extracted = extract_p11_p12_dataset(output_dir=Path(temp_dir) / "data")
            audited = audit_p11_p12_dataset(extracted["source"])

            self.assertEqual(len(audited["P11"]["training"]), 2000)
            self.assertEqual(len(audited["P11"]["validation"]), 200)
            self.assertEqual(len(audited["P12"]["training"]), 2000)
            self.assertEqual(len(audited["P12"]["validation"]), 200)
            self.assertEqual(
                audited["P11"]["manifest"]["xlsx_sha256"],
                "bdef5a08212bc7e4b30c099eeab6b960e968fd653c2f47622148ee8c0c3522fa",
            )

    def test_prepare_finetuning_jsonl_uses_chat_messages(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "training.jsonl"
            prepared = prepare_finetuning_jsonl(
                [{"prompt": "Pergunta", "response": "Resposta"}],
                "Sistema",
                output,
            )
            row = json.loads(prepared.read_text(encoding="utf-8").splitlines()[0])

            self.assertEqual(row["messages"][0], {"role": "system", "content": "Sistema"})
            self.assertEqual(row["messages"][1], {"role": "user", "content": "Pergunta"})
            self.assertEqual(row["messages"][2], {"role": "assistant", "content": "Resposta"})

    def test_p11_and_p12_prediction_scoring(self) -> None:
        self.assertTrue(score_prediction("P12", {"response": "郎"}, "郎"))
        self.assertFalse(score_prediction("P12", {"response": "郎"}, "郎。"))
        self.assertTrue(score_prediction("P11", {"task": "decode", "response": "郎"}, "郎"))
        self.assertTrue(score_prediction("P11", {"task": "validity", "response": "VALID; -"}, "VALID"))
        self.assertFalse(score_prediction("P11", {"task": "validity", "response": "INVALID; LR/<A,B>"}, "VALID"))

    def test_wilson_and_mcnemar_helpers(self) -> None:
        interval = wilson_interval(80, 100)
        self.assertGreater(interval["low"], 0.7)
        self.assertLess(interval["high"], 0.9)
        discordance = exact_mcnemar(
            [True, True, False, False],
            [True, False, True, False],
        )
        self.assertEqual(discordance["a_only"], 1)
        self.assertEqual(discordance["b_only"], 1)

    def test_package_experiment_output_creates_valid_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "experiment"
            output.mkdir()
            (output / "summary.json").write_text("{}", encoding="utf-8")
            archive = package_experiment_output(output, root / "experiment.zip")

            self.assertTrue(archive.is_file())
            import zipfile
            with zipfile.ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())
                self.assertIn("experiment/summary.json", bundle.namelist())


class P09P10DatasetTests(unittest.TestCase):
    def test_exact_ebnf_literal_escapes_quotes(self) -> None:
        self.assertEqual(ebnf_literal('郎 "X"'), '"郎 \\"X\\""' )

    def test_prepare_p09_p10_jsonl_uses_pilot_system_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "training.jsonl"
            prepared = prepare_p09_p10_jsonl(
                [{"prompt": "Pergunta P09", "response": "Resposta P09"}],
                "P09",
                output,
            )
            row = json.loads(prepared.read_text(encoding="utf-8").splitlines()[0])

            self.assertEqual(row["messages"][1]["content"], "Pergunta P09")
            self.assertEqual(row["messages"][2]["content"], "Resposta P09")
            self.assertIn("SWWC-BNF", row["messages"][0]["content"])


class Pilot02Pilot03Tests(unittest.TestCase):
    def test_audit_and_prepare_pilot02_p03_files(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            training = [
                {"messages": [{"role": "user", "content": f"Pergunta {i}"}, {"role": "assistant", "content": f"Resposta {i}"}]}
                for i in range(30)
            ]
            prompts = [
                {
                    "id": f"p{i}",
                    "categoria": "teste",
                    "messages": [{"role": "user", "content": f"Pergunta {i}"}, {"role": "assistant", "content": ""}],
                }
                for i in range(30)
            ]
            training_path = root / "piloto02_rev1_pt_zh_treino.jsonl"
            prompt_path = root / "piloto03_prompts.jsonl"
            training_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in training),
                encoding="utf-8",
            )
            prompt_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts),
                encoding="utf-8",
            )

            audited = audit_pilot02_p03(root)
            prepared = prepare_pilot02_jsonl(
                audited["training"],
                root / "prepared.jsonl",
            )

            self.assertEqual(len(audited["training"]), 30)
            self.assertEqual(len(audited["prompts"]), 30)
            self.assertEqual(len(prepared.read_text(encoding="utf-8").splitlines()), 30)


class UnifiedEvaluationTests(unittest.TestCase):
    def test_exact_score_normalizes_whitespace(self) -> None:
        self.assertEqual(normalize_response("  LR/< A, B > "), "LR/<A,B>")
        self.assertTrue(exact_score({"response": "LR/<A,B>"}, " LR/< A, B > "))
        self.assertFalse(exact_score({"gold": "郎"}, "好"))

    def test_package_output_creates_valid_zip(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            output = root / "P05"
            output.mkdir()
            (output / "summary.json").write_text("{}", encoding="utf-8")
            archive = package_output(output, root / "P05.zip")
            self.assertTrue(archive.is_file())
            import zipfile
            with zipfile.ZipFile(archive) as bundle:
                self.assertIsNone(bundle.testzip())


class DraftProtocolTests(unittest.TestCase):
    def test_embedded_draft_protocol_has_34_swpc_and_42_swwc(self) -> None:
        rows = read_protocol()

        self.assertEqual(len(rows), 76)
        self.assertEqual(sum(row["tipo"] == "SWPC" for row in rows), 34)
        self.assertEqual(sum(row["tipo"] == "SWWC" for row in rows), 42)


class NotebookMigrationManifestTests(unittest.TestCase):
    def test_manifest_records_all_code_cells(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = build_migration_manifest(
                manifest_path=Path(temp_dir) / "migration.json",
            )

            self.assertEqual(manifest["code_cells"], 58)
            self.assertEqual(len(manifest["cells"]), 58)
            self.assertTrue(all(entry["sha256"] for entry in manifest["cells"]))


class MigrationStatusTests(unittest.TestCase):
    def test_verify_migration_reports_complete_pilot_coverage(self) -> None:
        result = verify_migration()

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["extracted_cells"], 58)
        self.assertEqual(result["p11_dataset"], (2000, 200))
        self.assertEqual(result["p12_dataset"], (2000, 200))
        self.assertEqual(result["draft_protocol"]["total"], 76)


class ModelLoaderTests(unittest.TestCase):
    def test_resolve_hf_token_accepts_explicit_value(self) -> None:
        self.assertEqual(resolve_hf_token("hf_test"), "hf_test")

    def test_resolve_hf_token_rejects_missing_configuration(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "HF_TOKEN"):
                resolve_hf_token()


class P04DatasetTests(unittest.TestCase):
    def test_convert_p04_messages(self) -> None:
        converted = convert_p04_messages([
            {"messages": [{"role": "user", "content": "Pergunta"}, {"role": "assistant", "content": "Resposta"}]}
        ])
        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0]["messages"][1]["content"], "Resposta")


class P05P06DatasetTests(unittest.TestCase):
    def test_p05_builds_102_instructions(self) -> None:
        originals = [
            {"metadata": {}, "messages": [{"role": "user", "content": f"Pergunta {i}"}, {"role": "assistant", "content": f"Resposta {i}"}]}
            for i in range(30)
        ]
        originals.extend([
            {
                "metadata": {"tipo": "SWPC", "item": f"甲{i}"},
                "messages": [
                    {"role": "user", "content": "Pergunta"},
                    {"role": "assistant", "content": "Exemplo SWPC-BNF: LR/<Aa,Bb>"},
                ],
            }
            for i in range(24)
        ])

        records = build_p05_training(originals)

        self.assertEqual(len(records), 102)

    def test_p06_applies_exclusions_and_builds_105_instructions(self) -> None:
        excluded = ["看见", "吃饭", "读书", "打破", "桌子"]
        remaining = [f"词{i}" for i in range(25)]
        originals = [
            {"metadata": {}, "messages": [{"role": "user", "content": f"Pergunta {i}"}, {"role": "assistant", "content": f"Resposta {i}"}]}
            for i in range(30)
        ]
        originals.extend([
            {
                "metadata": {"tipo": "SWWC", "item": item},
                "messages": [
                    {"role": "user", "content": "Pergunta"},
                    {"role": "assistant", "content": "Exemplo SWWC-BNF: CO/<甲,乙>"},
                ],
            }
            for item in excluded + remaining
        ])

        records = build_p06_training(originals)

        self.assertEqual(len(records), 105)


class P07P08DatasetTests(unittest.TestCase):
    def test_p07_p08_sources_preserve_expected_hashes(self) -> None:
        self.assertEqual(
            SOURCE_SHA,
            "7b2176ae90248a9749ec037805c370ff17b47c786cef43c6153cef524aff2c93",
        )
        self.assertEqual(
            PREP_SHA,
            "2d9d03acd96f35b254ace552a67831865f301defe73f83d7cbdfffd262168641",
        )


if __name__ == "__main__":
    unittest.main()
