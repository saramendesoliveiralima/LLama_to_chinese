#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Ambiente virtual não encontrado. Crie com: make install"
  exit 1
fi

source "$VENV_DIR/bin/activate"
cd "$PROJECT_ROOT"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$HOME/.cache/ia-python}"

PARQUET_PATH="${1:-assets/dataset/corpus_20.parquet}"
shift || true

exec python src/app_ia/app_training_dataset.py --source-parquet "$PARQUET_PATH" "$@"
