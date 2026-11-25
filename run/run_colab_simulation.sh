#!/bin/bash
# Script de execução rápida para Google Colab ou servidores Linux com GPU
set -euo pipefail

echo "=== [1/5] Verificando dependências de sistema ==="
if ! command -v pdftotext &>/dev/null || ! command -v zstd &>/dev/null; then
  echo "Instalando dependências do sistema..."
  apt-get update -qq
  apt-get install -y -qq poppler-utils zstd
fi

echo "=== [2/5] Instalando requirements Python ==="
pip install -q -r ../requirements.txt

echo "=== [3/5] Verificando servidor Ollama ==="
if ! command -v ollama &>/dev/null; then
  echo "Instalando Ollama..."
  curl -fsSL https://ollama.com/install.sh | sh
fi

if ! curl -s http://localhost:11434/api/tags &>/dev/null; then
  echo "Iniciando Ollama serve em background..."
  ollama serve &
  sleep 4
fi

echo "=== [4/5] Garantindo download do modelo BASELINE ==="
ollama pull llama3.1:8b || ollama pull llama3:8b

echo "=== [5/5] Executando simulação completa com Prompt do Professor ==="
python3 -m ../src/app_simulation/simulation.py --count 5 --timeout 600 "$@"

echo "=== Simulação concluída com sucesso! Verifique outputs/ ==="
