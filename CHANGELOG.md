# Changelog

Todas as mudanças significativas neste projeto serão documentadas aqui.

O formato segue as recomendações do [Keep a Changelog](https://keepachangelog.com/pt-BR/1.0.0/)
e este projeto adota [Semantic Versioning](https://semver.org/lang/pt-BR/).

---

## [0.2.1] - 2026-09-10

### Adicionado

- Detecção dinâmica do banco SQLite (`swpc_bnf.sqlite` e `swpc_bnf_db.sqlite`, com suporte a `SWPC_DB_FILENAME`).
- Parser defensivo `extract_structure_from_content` com recuperação de campos JSON truncados e remoção de wrappers markdown.
- Exibição do status de validação SWPC (`[Válido]` / `[Inválido]`) diretamente na saída de cada prompt.
- Teste de regressão `test_extract_structure_tolerates_truncation_and_formatting` em `tests/test_swpc_grammar.py`.

### Modificado

- Aumento do valor padrão de `OLLAMA_NUM_PREDICT` de 128 para 256 tokens.
- Refinamento do System Prompt e Few-shot no Ollama para evitar explicações discursivas e notações inválidas.

## [0.2.0] - 2026-09-09

### Adicionado

- Configuração inicial do **Makefile** para automatizar configuração em Linux
- Cria scripts de execução para facilitar a execução sem muitos parâmetros no terminal
- Fundamentação Teórica com base no artigo 2411.15100v3 XGrammar 1
- Ollama local http://127.0.0.1:11434/api/chat

## [0.1.0] - 2026-08-29

### Adicionado

- Criação do ambiente virtual com `python3 -m venv .venv`.
- Criação do ambiente virtual.
- Instalação e atualização de `pip`, `setuptools` e `wheel`.
- Instalação das dependências via `requirements.txt`.
- Estrutura inicial do projeto.
- Consulta o arquivo assets/data/swpc_bnf.sqlite para análise e decodificação dos caracteres chineses.
- Implementa mecanismo de parser do XGrammar

## [0.0.0] - 2026-08-27

### Adicionado

- Implementa as primeiras ideias : app_sem e app_com
