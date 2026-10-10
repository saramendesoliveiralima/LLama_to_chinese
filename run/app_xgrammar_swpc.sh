#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1

VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Ambiente virtual não encontrado. Crie com: make install"
  exit 1
fi

source "$VENV_DIR/bin/activate"

HANZI="${1:-水}"

python src/app_legados/app_xgrammar_swpc.py --hanzi "$HANZI" --local-files-only

