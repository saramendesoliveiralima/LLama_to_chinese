#!/usr/bin/env python3
"""Organiza arquivos THUCNews1 em lotes sequenciais e os compacta em ZIP."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

SOURCE_DIR = Path("/home/luan/UnB Mestrado - CURSANDO/2026_02_IA2/THUCNews1")
TARGET_DIR = Path("/home/luan/UnB Mestrado - CURSANDO/2026_02_IA2/THUCNews1_training")
DATASET_SIZES = {
    "dt1": 1000,
    "dt2": 2000,
    "dt4": 4000,
    "dt8": 8000,
    "dt16": 16000,
    "dt32": 32000,
}


def collect_source_files(source_dir: Path) -> list[Path]:
    if not source_dir.exists():
        raise FileNotFoundError(f"Diretório de origem não encontrado: {source_dir}")

    files = [path for path in source_dir.rglob("*") if path.is_file()]
    files.sort(key=lambda path: path.relative_to(source_dir).as_posix())
    return files


def clean_target_tree(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)

    for child in target_dir.iterdir():
        if child.name.startswith("dt"):
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
        elif child.suffix.lower() == ".zip" and child.name.startswith("dt"):
            child.unlink()


def copy_flat_dataset(source_files: list[Path], source_root: Path, target_dir: Path, count: int, offset: int = 0) -> None:
    if count <= 0:
        raise ValueError("A quantidade de arquivos por pasta deve ser maior que zero.")

    if offset + count > len(source_files):
        raise ValueError(
            f"Quantidade insuficiente de arquivos na origem: {len(source_files)} disponíveis, "
            f"{offset + count} necessários."
        )

    selected_files = source_files[offset : offset + count]
    target_dir.mkdir(parents=True, exist_ok=True)

    for index, source_file in enumerate(selected_files, start=1):
        numbered_name = f"{index:06d}.txt"
        shutil.copy2(source_file, target_dir / numbered_name)


def zip_dataset(dataset_dir: Path, dataset_name: str) -> Path:
    archive_path = dataset_dir.parent / f"{dataset_name}.zip"

    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
        for file_path in sorted(dataset_dir.iterdir()):
            if file_path.is_file():
                zip_file.write(file_path, arcname=file_path.name)

    return archive_path


def organize_training_data(source_dir: Path = SOURCE_DIR, target_dir: Path = TARGET_DIR) -> list[Path]:
    source_files = collect_source_files(source_dir)
    clean_target_tree(target_dir)

    archives: list[Path] = []
    offset = 0
    for dataset_name, amount in DATASET_SIZES.items():
        dataset_dir = target_dir / dataset_name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        copy_flat_dataset(source_files, source_dir, dataset_dir, amount, offset=offset)
        archive_path = zip_dataset(dataset_dir, dataset_name)
        archives.append(archive_path)
        offset += amount

    return archives


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Organiza dados THUCNews1 em pastas dtN, numeradas e compactadas em ZIP.")
    parser.add_argument("--source", type=Path, default=SOURCE_DIR, help="Diretório da fonte original de dados")
    parser.add_argument("--target", type=Path, default=TARGET_DIR, help="Diretório de destino para organizar os datasets")
    args = parser.parse_args(argv)

    archives = organize_training_data(args.source, args.target)

    print(f"Origem: {args.source}")
    print(f"Destino: {args.target}")
    print("Arquivos zip gerados:")
    for archive in archives:
        print(f"- {archive.name} | {archive.parent}")


if __name__ == "__main__":
    main()
