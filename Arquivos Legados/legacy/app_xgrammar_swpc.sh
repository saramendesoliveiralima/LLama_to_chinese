#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Ambiente virtual não encontrado. Crie com: make install"
  exit 1
fi

cd "$PROJECT_ROOT"

HANZI="${1:-水}"

exec "$VENV_DIR/bin/python" src/app_legados/app_xgrammar_swpc.py --hanzi "$HANZI" --local-files-only
