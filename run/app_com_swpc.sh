#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1

# Caminho do ambiente virtual
VENV_DIR=".venv"

# Verifica se o ambiente virtual existe
if [ ! -d "$VENV_DIR" ]; then
  echo "Ambiente virtual não encontrado. Crie com: make install"
  exit 1
fi

# Ativa o ambiente virtual
source "$VENV_DIR/bin/activate"

# Executa o script Python
python src/app_legados/app_com_swpc.py
