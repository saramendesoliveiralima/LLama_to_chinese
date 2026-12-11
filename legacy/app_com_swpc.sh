#!/bin/bash
export PYTHONDONTWRITEBYTECODE=1

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/../.." && pwd)"
VENV_DIR="$PROJECT_ROOT/.venv"

# Verifica se o ambiente virtual existe
if [ ! -d "$VENV_DIR" ]; then
  echo "Ambiente virtual não encontrado. Crie com: make install"
  exit 1
fi

# Ativa o ambiente virtual
cd "$PROJECT_ROOT"

# Executa o script Python
exec "$VENV_DIR/bin/python" src/app_legados/app_com_swpc.py "$@"
