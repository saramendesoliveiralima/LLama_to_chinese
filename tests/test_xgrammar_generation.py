from __future__ import annotations

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.app_legados import app_xgrammar_swpc


class _InputIds:
    shape = (1, 3)


class _Batch(dict):
    def to(self, device: str):
        self.device = device
        return self


class _Generated:
    def __getitem__(self, selection):
        if isinstance(selection, slice):
            return "generated tokens"
        return self


class XGrammarGenerationTest(unittest.TestCase):
    def _runtime_mocks(self, *, chat_template: str | None):
        tokenizer = Mock()
        tokenizer.chat_template = chat_template
        tokenizer.eos_token_id = 2
        tokenizer.return_value = _Batch(input_ids=_InputIds())
        tokenizer.apply_chat_template.return_value = "formatted chat prompt"
        tokenizer.decode.return_value = "LR(水,木)"

        model = Mock()
        model.config.vocab_size = 100
        model.device = "cpu"
        model.generate.return_value = [_Generated()]

        grammar = Mock()
        grammar_compiler = Mock()
        grammar_compiler.compile_grammar.return_value = "compiled"
        logits_processor = Mock(return_value="processor")
        fake_xgrammar = SimpleNamespace(
            Grammar=SimpleNamespace(from_ebnf=Mock(return_value=grammar)),
            TokenizerInfo=SimpleNamespace(from_huggingface=Mock(return_value="tokenizer-info")),
            GrammarCompiler=Mock(return_value=grammar_compiler),
            contrib=SimpleNamespace(hf=SimpleNamespace(LogitsProcessor=logits_processor)),
        )
        return tokenizer, model, fake_xgrammar, grammar_compiler, logits_processor

    def test_generate_uses_hanzi_rule_chat_template_and_constrained_decoding(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            grammar_path = Path(temp_dir) / "grammar.bnf"
            grammar_path.write_text(
                '# HANZI_7 = 水\nHANZI_7 ::= "水"\nroot ::= HANZI_7\n',
                encoding="utf-8",
            )
            args = app_xgrammar_swpc.create_parser().parse_args(
                ["--grammar", str(grammar_path), "--hanzi", "水", "--max-new-tokens", "9"]
            )
            tokenizer, model, fake_xgrammar, compiler, processor = self._runtime_mocks(
                chat_template="available"
            )
            with (
                patch.object(app_xgrammar_swpc, "xgr", fake_xgrammar),
                patch.object(app_xgrammar_swpc, "AutoTokenizer") as tokenizer_loader,
                patch.object(app_xgrammar_swpc, "AutoModelForCausalLM") as model_loader,
            ):
                tokenizer_loader.from_pretrained.return_value = tokenizer
                model_loader.from_pretrained.return_value = model

                result = app_xgrammar_swpc.generate(args)

            self.assertEqual(result, "LR(水,木)")
            fake_xgrammar.Grammar.from_ebnf.assert_called_once()
            self.assertIn("HANZI_7 = 水", fake_xgrammar.Grammar.from_ebnf.call_args.args[0])
            fake_xgrammar.GrammarCompiler.assert_called_once_with("tokenizer-info")
            compiler.compile_grammar.assert_called_once_with(
                fake_xgrammar.Grammar.from_ebnf.call_args.args[0],
                root_rule_name="HANZI_7",
            )
            processor.assert_called_once_with("compiled")
            tokenizer.apply_chat_template.assert_called_once()
            model.generate.assert_called_once_with(
                input_ids=tokenizer.return_value["input_ids"],
                max_new_tokens=9,
                do_sample=False,
                pad_token_id=2,
                logits_processor=["processor"],
            )
            tokenizer.decode.assert_called_once_with("generated tokens", skip_special_tokens=True)

    def test_generate_uses_root_rule_and_explicit_prompt_without_chat_template(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            grammar_path = Path(temp_dir) / "grammar.bnf"
            grammar_path.write_text('root ::= "水"\n', encoding="utf-8")
            args = app_xgrammar_swpc.create_parser().parse_args(
                [
                    "--grammar",
                    str(grammar_path),
                    "--root-rule",
                    "root",
                    "--prompt",
                    "custom prompt",
                    "--local-files-only",
                ]
            )
            tokenizer, model, fake_xgrammar, compiler, _ = self._runtime_mocks(
                chat_template=None
            )
            with (
                patch.object(app_xgrammar_swpc, "xgr", fake_xgrammar),
                patch.object(app_xgrammar_swpc, "AutoTokenizer") as tokenizer_loader,
                patch.object(app_xgrammar_swpc, "AutoModelForCausalLM") as model_loader,
            ):
                tokenizer_loader.from_pretrained.return_value = tokenizer
                model_loader.from_pretrained.return_value = model
                app_xgrammar_swpc.generate(args)

            tokenizer_loader.from_pretrained.assert_called_once_with(
                args.model, local_files_only=True
            )
            model_loader.from_pretrained.assert_called_once_with(
                args.model,
                device_map="auto",
                dtype="auto",
                local_files_only=True,
            )
            compiler.compile_grammar.assert_called_once_with(
                'root ::= "水"\n',
                root_rule_name="root",
            )
            tokenizer.apply_chat_template.assert_not_called()
            tokenizer.assert_called_once_with("custom prompt", return_tensors="pt")

    def test_generate_validates_grammar_before_loading_model(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            grammar_path = Path(temp_dir) / "grammar.bnf"
            grammar_path.write_text("not valid", encoding="utf-8")
            args = app_xgrammar_swpc.create_parser().parse_args(
                ["--grammar", str(grammar_path)]
            )
            tokenizer, model, fake_xgrammar, _, _ = self._runtime_mocks(
                chat_template=None
            )
            error = ValueError("invalid grammar")
            fake_xgrammar.Grammar.from_ebnf.side_effect = error
            with (
                patch.object(app_xgrammar_swpc, "xgr", fake_xgrammar),
                patch.object(app_xgrammar_swpc, "AutoTokenizer") as tokenizer_loader,
                patch.object(app_xgrammar_swpc, "AutoModelForCausalLM") as model_loader,
            ):
                with self.assertRaisesRegex(ValueError, "invalid grammar"):
                    app_xgrammar_swpc.generate(args)

            tokenizer_loader.from_pretrained.assert_not_called()
            model_loader.from_pretrained.assert_not_called()

    def test_main_prints_the_generated_result(self) -> None:
        stdout = io.StringIO()
        with (
            patch("sys.argv", ["xgrammar", "--hanzi", "水"]),
            patch(
                "src.app_legados.app_xgrammar_swpc.generate",
                return_value="LR(水,木)",
            ) as generate,
            redirect_stdout(stdout),
        ):
            app_xgrammar_swpc.main()

        generate.assert_called_once()
        self.assertIn("Resultado (水): 'LR(水,木)'", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
