#!/usr/bin/env python3
"""Executa avaliação rápida de tradução e análise de frases em chinês (~15s por frase).

Pula o prompt gigante do professor (12 mil caracteres) e o PDF completo,
permitindo ver rapidamente o modelo traduzindo e explicando cada frase em português.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.app_simulation.simulation import (
    DEFAULT_MODEL_ROOT,
    DEFAULT_OUTPUT,
    PHRASES_FILE,
    simulate,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Roda apenas a análise e tradução de frases em chinês de forma rápida."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="BASELINE_LLAMA3_1_8B",
        help="Modelo a avaliar (padrão: 'BASELINE_LLAMA3_1_8B', responde em ~15s/frase). Ex: 'FINAL', 'dt1_snapshot'.",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=3,
        help="Quantidade de frases para traduzir/analisar (padrão: 3 -> leva ~40s no total).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=180,
        help="Tempo limite por frase em segundos (padrão: 180).",
    )
    parser.add_argument(
        "--phrases",
        type=Path,
        default=PHRASES_FILE,
        help="Arquivo JSON de frases em chinês (padrão: src/app_simulation/phrases.json).",
    )
    args = parser.parse_args()

    target = None if args.model.lower() == "all" else args.model
    include_baseline = target is None or "base" in target.lower()

    print("=" * 65)
    print(" Teste Rápido de Tradução e Análise de Frases Chinesas")
    print(f" - Modelo: {args.model}")
    print(f" - Quantidade de frases: {args.count}")
    print(f" - Tempo estimado: ~{args.count * 15}s")
    print("=" * 65)

    result = simulate(
        model_root=DEFAULT_MODEL_ROOT,
        output_dir=DEFAULT_OUTPUT,
        phrases_path=args.phrases,
        count=args.count,
        timeout=args.timeout,
        include_baseline=include_baseline,
        target_model=target,
        only_phrases=True,
    )

    run_dir = Path(result["run_dir"])
    for model_info in result["models"]:
        model_json = run_dir / f"{model_info['name']}.json"
        if not model_json.is_file():
            continue
        data = json.loads(model_json.read_text(encoding="utf-8"))
        md_lines = [
            f"# {data['name']} — Tradução e Análise de Frases",
            "",
            f"- **F1 Médio:** {data['summary']['average_score']:.2%}",
            f"- **Precisão:** {data['summary']['average_precision']:.2%}",
            f"- **Recall:** {data['summary']['average_recall']:.2%}",
            "",
        ]
        print(f"\n>>> Resultados do modelo: {data['name']} (F1 médio: {data['summary']['average_score']:.2%})")
        for idx, item in enumerate(data["results"], start=1):
            print("\n" + "-" * 65)
            print(f"[{idx}/{len(data['results'])}] Frase original: {item['phrase']}  |  F1: {item['score']:.2%}")
            print("-" * 65)
            print(item["response"])
            md_lines.extend([
                f"## Frase {idx}: `{item['phrase']}` (F1: {item['score']:.2%})",
                "",
                item["response"],
                "",
            ])
        md_report = run_dir / f"{data['name']}_traducoes.md"
        md_report.write_text("\n".join(md_lines), encoding="utf-8")
        print("\n" + "=" * 65)
        print(f" Relatório legível salvo em: {md_report}")
        print("=" * 65)


if __name__ == "__main__":
    main()
