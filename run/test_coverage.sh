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

cd "$PROJECT_ROOT"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$HOME/.cache/ia-python}"

echo "===================================================="
echo " Executando testes e coletando cobertura de código"
echo "===================================================="
"$VENV_DIR/bin/python" -m coverage run -m pytest "$@"

echo ""
echo "===================================================="
echo " Relatório de Cobertura no Terminal"
echo "===================================================="
"$VENV_DIR/bin/python" -m coverage report

echo ""
echo "===================================================="
echo " Gerando relatório navegável em HTML (htmlcov/)"
echo "===================================================="
"$VENV_DIR/bin/python" -m coverage html

echo ""
echo "Sucesso! Relatório HTML gerado em: htmlcov/index.html"
