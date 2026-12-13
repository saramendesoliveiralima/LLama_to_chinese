#!/bin/bash
# Script de execução rápida para Google Colab ou servidores Linux com GPU
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

echo "=== [1/5] Verificando dependências de sistema ==="
if ! command -v pdftotext &>/dev/null || ! command -v zstd &>/dev/null; then
  echo "Instalando dependências do sistema..."
  apt-get update -qq
  apt-get install -y -qq poppler-utils zstd
fi

echo "=== [2/5] Instalando requirements Python ==="
pip install -q -r "$PROJECT_ROOT/requirements.txt"

echo "=== [3/5] Verificando servidor Ollama ==="
if ! command -v ollama &>/dev/null; then
  echo "Instalando Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! curl -s http://localhost:11434/api/tags &>/dev/null; then
  echo "Iniciando Ollama serve em background..."
  nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
  sleep 5
fi

echo "=== [4/5] Garantindo download dos modelos base no Ollama ==="
ollama pull llama3:9b || true
ollama pull llama3:8b || true

if [ ! -d "$PROJECT_ROOT/outputs/training_model/final" ]; then
  echo "=== [4.5/5] Gerando snapshots e releases de treinamento ==="
  python3 -m src.app_ia.pipeline
fi

echo "=== [5/5] Executando experimento legado com Prompt do Professor ==="
python3 -m src.app_experimento.experimento --legacy --count 5 --timeout 600 "$@"

echo "=== Experimento concluído com sucesso! Verifique outputs/ ==="
