"""Ponto de entrada dos comandos da aplicação de IA."""

from __future__ import annotations

import argparse

from src.app_organizer import organizar_pasta_de_treinamento


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m src.app_ia")
    subparsers = parser.add_subparsers(dest="command", required=True)

    organize_parser = subparsers.add_parser(
        "organize",
        aliases=["organizar-pasta"],
        help="Organiza os arquivos de treinamento em lotes e arquivos ZIP.",
    )
    organize_parser.add_argument(
        "--source",
        required=True,
        help="Diretório da fonte original de dados",
    )
    organize_parser.add_argument(
        "--target",
        required=True,
        help="Diretório de destino para organizar os datasets",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = create_parser().parse_args(argv)

    if args.command in {"organize", "organizar-pasta"}:
        organizer_args = []
        if args.source is not None:
            organizer_args.extend(["--source", args.source])
        if args.target is not None:
            organizer_args.extend(["--target", args.target])
        organizar_pasta_de_treinamento.main(organizer_args)


if __name__ == "__main__":
    main()