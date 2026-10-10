#!/bin/bash
<<<<<<< HEAD
=======
export PYTHONDONTWRITEBYTECODE=1
>>>>>>> release/0.7.0

VENV_DIR=".venv"

if [ ! -d "$VENV_DIR" ]; then
  echo "Ambiente virtual não encontrado. Crie com: make install"
  exit 1
fi

source "$VENV_DIR/bin/activate"

HANZI="${1:-水}"

<<<<<<< HEAD
python src/app_ia/app_xgrammar_swpc.py --hanzi "$HANZI" --local-files-only
=======
python src/app_legados/app_xgrammar_swpc.py --hanzi "$HANZI" --local-files-only
>>>>>>> release/0.7.0

