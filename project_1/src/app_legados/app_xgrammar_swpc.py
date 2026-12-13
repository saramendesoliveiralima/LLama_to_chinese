"""Geração SWPC com decodificação restrita pelo XGrammar e Transformers."""

import argparse
import re
import sys
from pathlib import Path

import xgrammar as xgr
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.asset_directories import ASSETS_DIR_NAME, GRAMMAR_DIR_NAME

DEFAULT_GRAMMAR_PATH = BASE_DIR / ASSETS_DIR_NAME / GRAMMAR_DIR_NAME / "swpc.bnf"
DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"


def resolve_hanzi_rule(grammar: str, hanzi: str) -> str:
    """Obtém a regra de uma única entrada Hanzi no artefato SWPC gerado."""
    match = re.search(rf"^# (HANZI_\d+) = {re.escape(hanzi)}$", grammar, re.MULTILINE)
    if not match:
        raise ValueError(f"O caractere {hanzi!r} não possui uma regra HANZI no SWPC")
    return match.group(1)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gera uma estrutura SWPC com restrição de gramática em tempo de decodificação."
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Modelo compatível com Transformers")
    parser.add_argument(
        "--grammar",
        type=Path,
        default=DEFAULT_GRAMMAR_PATH,
        help="Arquivo EBNF/BNF compatível com XGrammar",
    )
    parser.add_argument(
        "--hanzi",
        help="Caractere-alvo; limita a geração à regra HANZI correspondente",
    )
    parser.add_argument(
        "--root-rule",
        default="root",
        help="Regra inicial alternativa; ignorada se --hanzi for informado",
    )
    parser.add_argument(
        "--prompt",
        help="Instrução ao modelo; por padrão é criada a partir de --hanzi",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Não baixa o modelo caso ele não esteja no cache local",
    )
    return parser


def generate(args: argparse.Namespace) -> str:
    grammar = args.grammar.read_text(encoding="utf-8")
    # Valida a sintaxe antes de carregar o modelo grande.
    xgr.Grammar.from_ebnf(grammar)
    root_rule = resolve_hanzi_rule(grammar, args.hanzi) if args.hanzi else args.root_rule

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, local_files_only=args.local_files_only
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        dtype="auto",
        local_files_only=args.local_files_only,
    )
    tokenizer_info = xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=model.config.vocab_size
    )
    compiled_grammar = xgr.GrammarCompiler(tokenizer_info).compile_grammar(
        grammar, root_rule_name=root_rule
    )
    processor = xgr.contrib.hf.LogitsProcessor(compiled_grammar)

    prompt = args.prompt or (
        f"Represente somente a estrutura SWPC do caractere chinês {args.hanzi}."
        if args.hanzi
        else "Represente somente uma estrutura SWPC válida."
    )
    messages = [
        {
            "role": "system",
            "content": "Responda somente com uma expressão válida para a gramática SWPC.",
        },
        {"role": "user", "content": prompt},
    ]
    if tokenizer.chat_template:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
        logits_processor=[processor],
    )
    generated = output[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def main() -> None:
    args = create_parser().parse_args()
    result = generate(args)
    print(f"Resultado ({args.hanzi or args.root_rule}): {result!r}")


if __name__ == "__main__":
    main()
