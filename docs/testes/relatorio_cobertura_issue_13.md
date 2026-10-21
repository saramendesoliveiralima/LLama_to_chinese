# Relatório de Integração do Coverage.py e Cobertura de Testes (Issue #13)

**Issue:** #13 - *Integrar Coverage.py para geração de relatórios de cobertura de testes em HTML*  
**Autor:** kassioalves  
**Data:** 2026-10-21  
**Status:** Concluído com sucesso  

---

## 1. Sumário Executivo

Este documento registra o atendimento integral aos critérios de aceitação da **Issue #13**: integração da ferramenta [Coverage.py](https://coverage.readthedocs.io/) ao projeto `LLama_to_chinese`, permitindo a coleta automatizada de métricas de cobertura de código durante a execução da suíte de testes automatizados e a geração de relatórios detalhados tanto no terminal quanto em formato HTML interativo e navegável.

---

## 2. Objetivos e Escopo Atendidos

| Item de Escopo | Status | Implementação |
| :--- | :---: | :--- |
| **Adicionar dependência `coverage`** | Concluído | Inclusão de `coverage>=7.0.0` e `pytest>=7.0.0` em `requirements.txt`. |
| **Configuração de coleta de cobertura** | Concluído | Criação do arquivo de configuração oficial `.coveragerc` com medição de branch coverage, filtro de fontes (`src/`) e omissão de testes/venv. |
| **Relatório textual no terminal** | Concluído | Comando `coverage report`, alvo `make test-cov` e script `./run/test_coverage.sh`. |
| **Relatório HTML interativo** | Concluído | Geração configurada na pasta padrão `htmlcov/`, acessível por `htmlcov/index.html`. |
| **Comando ou script documentado** | Concluído | Script executável `./run/test_coverage.sh` e alvos `test-cov`, `test-cov-html` e `clean-cov` no `Makefile`. |
| **Validação para toda a suíte** | Concluído | 99 testes unitários executados com sucesso (100% aprovados) com cobertura reportada de 71% sobre a base `src/`. |

---

## 3. Arquitetura e Configurações Implementadas

### 3.1. Arquivo de Configuração `.coveragerc`

O arquivo [.coveragerc](file:///Users/kassioalves/LLama_to_chinese/.coveragerc) centraliza os parâmetros de medição:

```ini
[run]
source = src
branch = True
omit =
    tests/*
    .venv/*

[report]
show_missing = True
skip_empty = True
exclude_lines =
    pragma: no cover
    def __repr__
    if __name__ == .__main__.:
    raise NotImplementedError
    if TYPE_CHECKING:

[html]
directory = htmlcov
title = Cobertura de Testes - LLama to Chinese
```

- **`source = src`**: Foca a medição estritamente no código-fonte de aplicação, evitando distorções decorrentes de contabilizar os próprios arquivos de teste.
- **`branch = True`**: Avalia a cobertura de ramificações lógicas (condicionais e laços `if`/`else`/`while`), fornecendo uma análise muito mais rigorosa que a simples contagem de linhas executadas.
- **`directory = htmlcov`**: Garante que o relatório HTML gerado seja sempre alocado em `htmlcov/`.

---

## 4. Modos de Execução

### 4.1. Via Script Dedicado (Recomendado)

O script executável [run/test_coverage.sh](file:///Users/kassioalves/LLama_to_chinese/run/test_coverage.sh) executa todo o fluxo em uma única chamada:

```bash
./run/test_coverage.sh
```

Fluxo executado pelo script:
1. Valida a existência do ambiente virtual `.venv`.
2. Executa a suíte de testes com cobertura via `coverage run -m pytest`.
3. Emite o relatório tabular resumido diretamente no terminal (`coverage report`).
4. Compila o relatório HTML completo em `htmlcov/index.html` (`coverage html`).

### 4.2. Via Makefile

O [Makefile](file:///Users/kassioalves/LLama_to_chinese/Makefile) fornece atalhos integrados ao ambiente virtual:

```bash
# Executa testes com exibição de relatório no terminal
make test-cov

# Executa testes e compila o relatório HTML em htmlcov/
make test-cov-html

# Remove relatórios e arquivos de cache gerados pelo coverage
make clean-cov
```

### 4.3. Via Comandos Diretos de Linha de Comando (CLI)

Com o ambiente virtual ativado (`source .venv/bin/activate`):

```bash
# 1. Execução dos testes e coleta de dados
coverage run -m pytest

# 2. Exibição do relatório no terminal
coverage report

# 3. Geração do relatório interativo em HTML
coverage html
```

---

## 5. Visualização do Relatório HTML

Após a execução, o relatório HTML estará disponível em:

- **Diretório:** `htmlcov/`
- **Ponto de entrada:** [htmlcov/index.html](file:///Users/kassioalves/LLama_to_chinese/htmlcov/index.html)

Para abrir no navegador:

- **macOS:**
  ```bash
  open htmlcov/index.html
  ```
- **Linux:**
  ```bash
  xdg-open htmlcov/index.html
  ```
- **Windows (PowerShell):**
  ```powershell
  Start-Process htmlcov/index.html
  ```

### Recursos da Interface HTML
- **Visão por arquivo:** Listagem detalhada de todos os módulos de `src/`, linhas totais, linhas executadas e linhas faltantes.
- **Visualização de código anotada:** Linhas cobertas em verde, linhas sem cobertura destacadas em vermelho e branches parciais em amarelo.
- **Filtro interativo:** Busca instantânea por nome de arquivo e atalhos de teclado (`f`, `s`, `m`, `x`, `c`).
- **Navegação por funções e classes:** Seções dedicadas `function_index.html` e `class_index.html`.

---

## 6. Resultados da Validação da Suíte de Testes

- **Total de Testes:** **99 testes** executados e aprovados (0 falhas, 0 erros).
- **Cobertura Total de Código:** **71%** (incluindo cobertura de branches: 2.051 instruções, 618 ramos).

### Tabela de Cobertura por Módulo

| Módulo | Declarações | Ausentes | Ramos | Ramos Parciais | Cobertura (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `src/app_organizer/organizar_pasta_de_treinamento.py` | 62 | 1 | 24 | 2 | **97%** |
| `src/app_ia/pipeline/publishing.py` | 36 | 1 | 4 | 1 | **95%** |
| `src/app_ia/pipeline/rounds.py` | 65 | 4 | 16 | 3 | **91%** |
| `src/app_ia/dataset_builder.py` | 216 | 16 | 66 | 11 | **90%** |
| `src/app_ia/pipeline/common.py` | 89 | 6 | 32 | 6 | **90%** |
| `src/app_ia/__main__.py` | 19 | 0 | 6 | 3 | **88%** |
| `src/app_ia/parquet_reader.py` | 107 | 13 | 46 | 8 | **85%** |
| `src/app_legados/app_rl_swpc_parser.py` | 199 | 25 | 56 | 10 | **85%** |
| `src/app_ia/training_pipeline.py` | 2 | 0 | 0 | 0 | **100%** |
| `src/app_ia/pipeline/config.py` | 12 | 0 | 0 | 0 | **100%** |
| `src/app_ia/pipeline/__init__.py` | 7 | 0 | 0 | 0 | **100%** |
| `src/app_ia/training/__init__.py` | 2 | 0 | 0 | 0 | **100%** |
| `src/asset_directories.py` | 7 | 0 | 0 | 0 | **100%** |
| `src/output_directories.py` | 4 | 0 | 0 | 0 | **100%** |
| `src/app_ia/services.py` | 22 | 5 | 0 | 0 | **77%** |
| `src/app_ia/training/engine.py` | 168 | 37 | 62 | 18 | **73%** |
| `src/app_ia/pipeline/runner.py` | 81 | 19 | 20 | 0 | **69%** |
| `src/app_ia/pipeline/cli.py` | 41 | 12 | 4 | 0 | **64%** |
| `src/app_ia/tokenizer.py` | 155 | 49 | 54 | 5 | **63%** |
| `src/app_legados/app_com_swpc.py` | 338 | 135 | 118 | 18 | **58%** |
| `src/app_legados/app_xgrammar_swpc.py` | 48 | 20 | 6 | 1 | **57%** |
| `src/app_simulation/simulation.py` | 267 | 111 | 84 | 14 | **56%** |
| `src/app_legados/app_training_dataset.py` | 50 | 27 | 14 | 1 | **38%** |
| `src/app_ia/tokenized_example_exporter.py` | 48 | 48 | 6 | 0 | **0%** |
| **TOTAL GERAL** | **2051** | **534** | **618** | **101** | **71%** |

---

## 7. Preparação para Integração com CI/CD

Com a padronização realizada:
1. Arquivos `.coverage*` e `htmlcov/` estão devidamente incluídos em `.gitignore` e excluídos dos pacotes gerados por `make package`.
2. Um job de CI (como GitHub Actions) pode facilmente executar `make test-cov-html` e publicar o diretório `htmlcov/` como artefato (*artifact*) de build ou como GitHub Pages para acompanhamento contínuo.
3. É possível estipular metas mínimas de cobertura adicionando a flag `--fail-under=<porcentagem>` no `coverage report`.
