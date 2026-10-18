# Makefile para instalação do ambiente virtual e dependências do projeto em Linux

# Nome do ambiente virtual
VENV_DIR = .venv

# Atalho para o binário Python dentro do venv
PYTHON = $(VENV_DIR)/bin/python

# Mantém bytecode fora do workspace.
PYTHONPYCACHEPREFIX ?= $(HOME)/.cache/ia-python
PYTHON_ENV = PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=$(PYTHONPYCACHEPREFIX)

.PHONY: install activate permissoes test test-cov test-cov-html simulation simulation-small simulation-summary package clean

# Criação do ambiente virtual
$(VENV_DIR)/bin/activate: 
	python3 -m venv $(VENV_DIR)

# Instalação das dependências
install: $(VENV_DIR)/bin/activate
	$(PYTHON) -m pip install --upgrade pip setuptools wheel
	$(PYTHON) -m pip install -r requirements.txt

# Ativar o ambiente virtual (apenas informativo)
activate:
	@echo "Para ativar o ambiente, rode:"
	@echo "source $(VENV_DIR)/bin/activate"

permissoes:
	chmod u+x ./run/app_tokenizer.sh
	chmod u+x ./run/app_sem.sh
	chmod u+x ./run/app_com.sh
	chmod u+x ./run/app_com_swpc.sh
	chmod u+x ./run/app_xgrammar_swpc.sh

# Validação da gramática SWPC e de seu gerador
test: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m unittest discover -s tests -v

# Execução dos testes com relatório de cobertura no terminal (Issue #8)
test-cov: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m coverage run -m unittest discover -s tests
	$(PYTHON_ENV) $(PYTHON) -m coverage report -m

# Geração de relatório de cobertura em HTML
test-cov-html: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m coverage run -m unittest discover -s tests
	$(PYTHON_ENV) $(PYTHON) -m coverage html -d outputs/coverage_html

# Executa as 100 frases nos snapshots e na release via Ollama.
simulation: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_simulation.simulation

# Executa uma amostra curta para validar a configuração da simulação.
simulation-small: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_simulation.simulation --count 10

# Exibe o resumo da última simulação salva.
simulation-summary:
	@test -f outputs/simulation/comparison_summary.txt || (echo "Nenhum resumo de simulação encontrado." && exit 1)
	@cat outputs/simulation/comparison_summary.txt

# Compacta o projeto sem dados de entrada, saídas geradas ou ambiente virtual.
package:
	@command -v zip >/dev/null 2>&1 || (echo "Comando 'zip' não encontrado." && exit 1)
	rm -f ia.zip
	zip -r ia.zip . \
		-x "assets/*" "outputs/*" ".venv/*" "ia.zip" \
		-x "**/__pycache__/*" "*.pyc"
	@echo "Pacote criado: ia.zip"

# Limpeza do ambiente virtual
clean:
	rm -rf $(VENV_DIR)
