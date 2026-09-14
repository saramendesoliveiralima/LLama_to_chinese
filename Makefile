# Makefile para instalação do ambiente virtual e dependências do projeto em Linux

# Nome do ambiente virtual
VENV_DIR = .venv

# Atalho para o binário Python dentro do venv
PYTHON = $(VENV_DIR)/bin/python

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
	chmod u+x ./run/app_sem.sh
	chmod u+x ./run/app_com.sh
	chmod u+x ./run/app_com_swpc.sh
	chmod u+x ./run/app_xgrammar_swpc.sh

# Validação da gramática SWPC e de seu gerador
test: $(VENV_DIR)/bin/activate
	$(PYTHON) -m unittest discover -s tests -v

# Limpeza do ambiente virtual
clean:
	rm -rf $(VENV_DIR)
