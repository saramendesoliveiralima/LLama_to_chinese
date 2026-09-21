#!/bin/bash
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

exec python src/app_ia/organizar_pasta_de_treinamento.py "$@"
