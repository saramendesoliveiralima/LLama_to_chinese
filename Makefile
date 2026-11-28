# Makefile para instalação do ambiente virtual e dependências do projeto em Linux

# Nome do ambiente virtual
VENV_DIR = .venv

# Atalho para o binário Python dentro do venv
PYTHON = $(VENV_DIR)/bin/python
VERSION = $(shell sed -n 's/^__version__ = "\([^"]*\)"/\1/p' src/version.py)
PACKAGE_FILE = packages/IA_LLAMA_$(VERSION).zip

# Mantém bytecode fora do workspace.
PYTHONPYCACHEPREFIX ?= $(HOME)/.cache/ia-python
PYTHON_ENV = PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=$(PYTHONPYCACHEPREFIX)

.PHONY: install activate permissoes test test-pytest test-cov test-cov-html experimento experimento-small experimento-summary package clean pycache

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
	chmod u+x ./run/*.sh ./run/legacy/*.sh

# Validação da suíte de testes com unittest
test: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m unittest discover -s tests -v

# Validação da suíte de testes com pytest
test-pytest: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m pytest

# Execução dos testes com relatório de cobertura no terminal
test-cov: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m coverage run -m pytest
	$(PYTHON_ENV) $(PYTHON) -m coverage report

# Geração de relatório de cobertura em HTML (salvo em htmlcov/)
test-cov-html: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m coverage run -m pytest
	$(PYTHON_ENV) $(PYTHON) -m coverage html
	@echo "Relatório HTML gerado em: htmlcov/index.html"

# Executa as frases e referências configuradas nos modelos publicados.
experimento: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.experimento

# Executa uma amostra curta do fluxo legado.
experimento-small: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.experimento --legacy --count 10

# Exibe o resumo mais recente do fluxo legado.
experimento-summary:
	@test -f outputs/experimento/legacy/comparison_summary.txt || (echo "Nenhum resumo do experimento legado encontrado." && exit 1)
	@cat outputs/experimento/legacy/comparison_summary.txt

# Compacta o projeto sem dados de entrada, saídas geradas ou ambiente virtual.
package:
	@command -v zip >/dev/null 2>&1 || (echo "Comando 'zip' não encontrado." && exit 1)
	@test -n "$(VERSION)" || (echo "Não foi possível determinar a versão em src/version.py." && exit 1)
	mkdir -p packages
	rm -f "$(PACKAGE_FILE)"
	zip -r "$(PACKAGE_FILE)" . \
		-x "assets/*" "outputs/*" ".venv/*" ".git/*" ".pytest_cache/*" "packages/*" \
		-x "htmlcov/*" ".coverage*" \
		-x "**/__pycache__/*" "*.pyc"
	@echo "Pacote criado: $(PACKAGE_FILE)"

# Limpeza do ambiente virtual
clean:
	rm -rf $(VENV_DIR)

# Limpeza de relatórios e caches de cobertura
clean-cov:
	rm -rf htmlcov .coverage .coverage.*

# Remove caches do Python e do pytest no projeto e em suas subpastas.
pycache:
	find . -type d \( -name '__pycache__' -o -name '.pytest_cache' \) -prune -exec rm -rf -- {} +
