#!/usr/bin/env python3
"""Executa exclusivamente o teste do Prompt do Professor (SWPC/SWWC-BNF).

Permite avaliar um modelo específico (ex: FINAL, BASELINE_LLAMA3_1_8B) ou todos
os modelos de forma rápida, sem executar as 100 frases e sem processar o PDF.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app_simulation.simulation import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_OUTPUT,
    DEFAULT_PROFESSOR_PROMPT,
    DEFAULT_PROFESSOR_TEST_OUTPUT,
    simulate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa exclusivamente o Prompt de Teste do Professor no modelo desejado."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="FINAL",
        help=(
            "Modelo a ser avaliado (padrão: 'FINAL'). "
            "Exemplos: 'BASELINE_LLAMA3_1_8B', 'FINAL', 'dt1_snapshot', ou 'all' para todos."
        ),
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=DEFAULT_PROFESSOR_PROMPT,
        help="Caminho do arquivo de prompt do professor (padrão: assets/prompt/prompt_professor_swpc_swwc.txt).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Tempo limite em segundos para a inferência (padrão: 600).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_PROFESSOR_TEST_OUTPUT,
        help="Diretório onde salvar as respostas (padrão: outputs/professor_test).",
    )
    parser.add_argument(
        "--training-model-dir",
        type=Path,
        default=DEFAULT_MODEL_ROOT,
        help="Diretório raiz com snapshots e releases treinados (padrão: outputs/training_model).",
    )
    args = parser.parse_args()

    target = None if args.model.lower() == "all" else args.model
    include_baseline = target is None or "base" in target.lower()

    print("=" * 60)
    print(" Executando EXCLUSIVAMENTE o Prompt de Teste do Professor")
    print(f" - Modelo(s): {args.model}")
    print(f" - Prompt: {args.prompt_file}")
    print(f" - Timeout: {args.timeout}s")
    print("=" * 60)

    result = simulate(
        model_root=args.training_model_dir,
        output_dir=DEFAULT_OUTPUT,
        count=1,
        timeout=args.timeout,
        professor_prompt_path=args.prompt_file,
        professor_test_output_dir=args.output_dir,
        include_baseline=include_baseline,
        target_model=target,
        only_professor_prompt=True,
    )

    prof_dir = result.get("professor_test_dir")
    print("\n" + "=" * 60)
    print(f" Teste Concluído! Relatórios salvos em: {prof_dir}")
    print("=" * 60)

    if prof_dir and Path(prof_dir).is_dir():
        for md_file in sorted(Path(prof_dir).glob("*.md")):
            print(f"\n[Resposta do Modelo: {md_file.stem}]")
            print("-" * 40)
            print(md_file.read_text(encoding="utf-8"))
            print("-" * 40)


if __name__ == "__main__":
    main()
