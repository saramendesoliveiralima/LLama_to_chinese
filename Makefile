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

# Audita e prepara os experimentos P11/P12 incorporados do notebook mais recente.
p11-p12-audit: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P11 --audit-only

p11-train: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P11

p12-train: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P12

p11-evaluate: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P11 --evaluate --adapter outputs/training/P11_06122026/adapter_final

p12-evaluate: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P12 --evaluate --adapter outputs/training/P12_06122026/adapter_final

p11-evaluate-xgrammar: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P11 --evaluate --xgrammar --adapter outputs/training/P11_06122026/adapter_final

p12-evaluate-xgrammar: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p11_p12 P12 --evaluate --xgrammar --adapter outputs/training/P12_06122026/adapter_final

p09-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p09-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p09_p10 P09 --source "$(SOURCE)" --audit-only

p10-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p10-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p09_p10 P10 --source "$(SOURCE)" --audit-only

p09-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p09-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p09_p10 P09 --source "$(SOURCE)"

p10-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p10-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p09_p10 P10 --source "$(SOURCE)"

p09-evaluate: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p09-evaluate"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p09_p10 P09 --source "$(SOURCE)" --evaluate --adapter outputs/training/P09_06122026/adapter_final

p10-evaluate: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p10-evaluate"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p09_p10 P10 --source "$(SOURCE)" --evaluate --adapter outputs/training/P10_06122026/adapter_final

p07-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p07_p08 make p07-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p07_p08 P07 --source "$(SOURCE)" --audit-only

p08-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p07_p08 make p08-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p07_p08 P08 --source "$(SOURCE)" --audit-only

p07-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p07_p08 make p07-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p07_p08 P07 --source "$(SOURCE)"

p08-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p07_p08 make p08-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p07_p08 P08 --source "$(SOURCE)"

p05-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p05_p06 make p05-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p05_p06 P05 --source "$(SOURCE)" --audit-only

p06-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p05_p06 make p06-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p05_p06 P06 --source "$(SOURCE)" --audit-only

p05-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p05_p06 make p05-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p05_p06 P05 --source "$(SOURCE)"

p06-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p05_p06 make p06-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p05_p06 P06 --source "$(SOURCE)"

p04-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p04 make p04-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p04 --source "$(SOURCE)" --audit-only

p04-control-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p04 make p04-control-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p04 --source "$(SOURCE)" --variant control

p04-experimental-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/dataset_p04 make p04-experimental-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.p04 --source "$(SOURCE)" --variant experimental

piloto02-audit: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/pilotos02_03 make piloto02-audit"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.pilot_baseline --source "$(SOURCE)" --action audit

piloto02-train: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/pilotos02_03 make piloto02-train"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.pilot_baseline --source "$(SOURCE)" --action train

piloto03-baseline: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/pilotos02_03 make piloto03-baseline"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.pilot_baseline --source "$(SOURCE)" --action evaluate

piloto03-evaluate: $(VENV_DIR)/bin/activate
	@test -n "$(SOURCE)" || (echo "Use SOURCE=/caminho/pilotos02_03 make piloto03-evaluate"; exit 1)
	@test -n "$(ADAPTER)" || (echo "Use ADAPTER=/caminho/adaptador make piloto03-evaluate"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.pilot_baseline --source "$(SOURCE)" --action evaluate --adapter "$(ADAPTER)"

model-load-check: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.model_loader

migration-audit: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.migration_status

evaluation: $(VENV_DIR)/bin/activate
	@test -n "$(PILOT)" || (echo "Use PILOT=P05 SOURCE=/caminho ADAPTER=/caminho make evaluation"; exit 1)
	@test -n "$(SOURCE)" || (echo "Use PILOT=P05 SOURCE=/caminho ADAPTER=/caminho make evaluation"; exit 1)
	@test -n "$(ADAPTER)" || (echo "Use PILOT=P05 SOURCE=/caminho ADAPTER=/caminho make evaluation"; exit 1)
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.evaluation "$(PILOT)" --source "$(SOURCE)" --adapter "$(ADAPTER)" --package $(EXTRA)

export-notebook: $(VENV_DIR)/bin/activate
	$(PYTHON_ENV) $(PYTHON) -m src.app_experimento.notebook_migration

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
