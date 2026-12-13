# Changelog

Todas as mudanças significativas neste projeto serão documentadas aqui.

O formato segue as recomendações do [Keep a Changelog](https://keepachangelog.com/pt-BR/1.0.0/)
e este projeto adota [Semantic Versioning](https://semver.org/lang/pt-BR/).

## [0.16.0] - 2026-12-08

### Adicionado

- Migração organizada do notebook `experimento_ultimo.ipynb` para módulos
  executáveis P01-P12 do projeto, preservando todas as 58 células em
  `notebooks/experimento_ultimo_extracted/`
- Dados P11/P12 revisados de 06/12/2026 incorporados ao repositório em
  `assets/data/SWPC_06122026_DADOS_P11_P12.zip`, com extração segura,
  validação SHA-256 e auditoria de 2.000 exemplos de treino e 200 de validação
  para cada piloto
- Protocolo XS-BNF v0.1 DRAFT incorporado em
  `assets/data/XS_BNF_v01_76_DRAFT.jsonl`, com 34 itens SWPC e 42 itens SWWC
- Módulos de preparação, auditoria e treino dos pilotos P04, P05/P06,
  P07/P08, P09/P10 e P11/P12
- Módulo de carregamento seguro do modelo-base Llama 3 em quantização NF4
  em `src/app_experimento/model_loader.py`
- Módulos para auditoria e comparação dos Pilotos 02/03, incluindo baseline
  corrigido, treino QLoRA e exportação JSON/CSV
- Avaliação comparativa unificada P04-P12 em quatro condições:
  base livre, adaptador livre, base com XGrammar e adaptador com XGrammar
- Métricas Wilson e McNemar, empacotamento em ZIP e suporte opcional a backup
  remoto via Kaggle
- Exportador automático das células Python do notebook
  `experimento_ultimo.ipynb`
- Auditoria consolidada P01-P12 em
  `src/app_experimento/migration_status.py`, com verificação dos módulos,
  das células extraídas e dos datasets P11/P12
- Scripts executáveis para carregamento do modelo, pilotos P02-P12,
  avaliação comparativa e auditoria da migração

### Modificado

- Motor de fine-tuning ampliado com scheduler, warmup, otimizador, gradiente
  máximo, limite de checkpoints e retomada do melhor modelo
- Configurações P11/P12 preservadas: P11 com 2 épocas e comprimento máximo
  512; P12 com 3 épocas e comprimento máximo 384
- Configuração P09/P10 preservada com rank 16, alpha 32, 2 épocas e
  validação dos hashes dos corpora
- Configuração P07/P08 preservada com rank 16, alpha 32, 3 épocas e
  exclusões determinadas pela auditoria dos dados
- Configuração P05/P06 preservada com 102 e 105 instruções auditadas,
  respectivamente, e controle de vazamento de testes
- Alvos Make ampliados para auditoria, treino, avaliação, exportação e
  empacotamento dos pilotos
- Documentação ampliada no README com os comandos P02-P12 e os requisitos
  dos datasets externos

### Verificado

- Auditoria P11/P12 aprovada com os dados incorporados
- Auditoria consolidada P01-P12 reporta 58 células extraídas e nenhum módulo
  migrado ausente
- 17 testes focados da migração P01-P12 aprovados

## [0.15.0] - 2026-11-24

### Adicionado

- Arquivos do prompt de teste de transferência estrutural do professor (SWPC/SWWC-BNF) em `assets/prompt/` e `assets/test/` nos formatos `.txt`, `.md` e `.pdf`
- Execução automática do prompt do professor no início da avaliação de cada modelo em `src/app_experimento/experimento.py`, gerando relatórios em `outputs/professor_test/`
- Notebook de execução para Google Colab com aceleração por GPU em `notebooks/experimento_colab.ipynb` e script auxiliar `run/run_colab_experimento.sh`
- Modelo baseline `llama3:9b` integrado ao experimento como `BASELINE_LLAMA3_9B`, passando a ser avaliado antes dos modelos treinados
- Validação automática da disponibilidade dos modelos no servidor Ollama por meio da API HTTP local, com mensagens claras para modelos ausentes ou serviço indisponível
- Dependência `requests` para comunicação com a API REST do Ollama
- Documentação da estrutura do banco SWPC/SWWC em `assets/data/README.md` e definição das tabelas em `assets/data/estrutura.sql`
- Dez arquivos JSON de exemplos tokenizados em `outputs/tokenized/`, acompanhados do índice `outputs/tokenized/index.json`

### Modificado

- Execução de prompts pelo Ollama passou a usar `POST /api/generate` em vez do comando `ollama run`, preservando os metadados de início, término e resultado da geração
- Aplicação renomeada de `src/app_simulation` para `src/app_experimento`, com o ponto de entrada `src.app_experimento.experimento`, os scripts, testes, documentação e notebook correspondentes; os dados e resultados usam `outputs/experimento/`
- Fluxo principal evoluído para ler frases de `outputs/experimento/frases/`, executá-las em cada modelo publicado, salvar respostas em `outputs/experimento/obtida/<MODELO>/` e compará-las com as referências de `outputs/experimento/esperada/`
- Comparador passou a avaliar tokens, cobertura de caracteres, componentes SWPC e subárvores, concedendo crédito parcial para partes corretas e produzindo relatórios TSV por modelo e frase, com métricas e ranking
- Respostas dos modelos são aceitas somente como JSON válido; respostas inválidas são registradas como falhas de formato, sem fallback ou reinterpretação do texto
- Terminal agora informa o modelo e a frase em execução, o resultado de cada inferência e o ranking final; o fluxo anterior permanece acessível explicitamente com `--legacy`
- Diretórios `outputs/` e `output/` passam a ser rastreáveis pelo Git, removendo-os das regras de exclusão do `.gitignore`

## [0.14.0] - 2026-11-18

### Adicionado

- Versões brutas das planilhas morfológicas SWPC/SWWC v2.2 preservadas em `assets/data/raw/` nos formatos `.xlsx` e `.csv` (`swpc_hanzi_v2.2`, `swwc_words_v2.2` e `swpc_macros_v2.2`)
- Script automatizado de ingestão e atualização do banco SQLite `scripts/update_swpc_db_from_xlsx.py`, com parser de expressões BNF recursivo para JSON
- Backup de segurança da versão prévia do banco em `assets/data/swpc_bnf_db.sqlite.backup_v0.13.0`
- 39 novos caracteres e radicais chineses adicionados à base (como `虇`, `冐`, `⺌`, `碓`, `尔`, `妦`, `呿`, `冄`, `绮`, `抆`, `㡀`, `飠`), totalizando 3.869 caracteres únicos

### Corrigido

- Ordenação sequencial visual de componentes e radicais corrigida em mais de 2.000 caracteres Hanzi na tabela `hanzi_swpc` (ex: `球` padronizado para `王 + 求` e `班` para `王 + 〢 + 王`)
- Resolução de mais de 300 inconsistências morfológicas reportadas e incorporação das revisões SWPC com novas macros
- Classificação e identificação correta de primitivos de nível L1 (ex: `犬` e `戉`)
- Re-vinculação integral de todas as 5.315 ocorrências em `swwc_word_components` aos identificadores atualizados de `hanzi`

### Verificado

- Suíte completa de testes aprovada com 187 testes bem-sucedidos

## [0.13.0] - 2026-11-07

### Modificado

- Reduz de cinco para três snapshots intermediários (`dt1`, `dt2` e `dt3`), com lotes de 25, 50 e 100 arquivos; as releases são geradas em seguida e `FINAL` permanece como artefato final
- Após as frases comparativas, analisa `assets/test/Chinese_test_22082026_v03.pdf` com cada modelo e salva as respostas em `outputs/final_test/`

## [0.12.1] - 2026-11-03

### Modificado

- Tamanhos dos lotes de treinamento ajustados para 25, 50, 100, 200 e 400 arquivos nas rodadas `dt1` a `dt5`

## [0.12.0] - 2026-10-31

### Adicionado

- Opção `--publish-ollama` para mesclar e registrar no Ollama os modelos treinados de cada snapshot, release e versão `FINAL`, com as tags registradas nos manifestos
- Suporte à simulação direta de modelos já registrados no Ollama, sem recriá-los a cada execução

### Modificado

- Rodadas de treinamento reorganizadas para `dt1` a `dt5`, com lotes de 50, 100, 200, 400 e 800 arquivos, respectivamente

## [0.11.0] - 2026-10-27

### Adicionado

- Função `cleanup_round_staging` em `src/app_ia/pipeline/common.py` para descarte e limpeza segura de arquivos temporários de staging (work)
- Funções `convert_jsonl_to_parquet` e `benchmark_dataset_compression` em `src/app_ia/dataset_builder.py` para conversão streaming em lotes e aferição comparativa de economia de espaço (JSONL vs Parquet snappy/zstd/gzip vs JSONL gzip)
- Opções `--keep-work-artifacts`, `--export-parquet` e `--parquet-compression` adicionadas à CLI do pipeline (`src/app_ia/pipeline/cli.py`) e ao runner
- Exportação opcional de artefatos de fine-tuning e dataset SWPC em formato Parquet comprimido dentro dos snapshots, preservando compatibilidade integral com o treinamento PEFT/Transformers
- Testes dedicados para ciclo de vida de staging, exportação Parquet e benchmark de compressão em `tests/test_model_training.py` e `tests/test_training_dataset.py`

### Otimizado

- Eliminação de duplicações redundantes entre a pasta `work` e as pastas `snapshots/{round}_snapshot`: os artefatos gerados são consolidados no snapshot definitivo por movimentação atômica, poupando ~1,29 GB por ciclo
- Descarte automático das pastas de arquivos de texto extraídos de arquivos ZIP após a geração do dataset da rodada
- Limpeza automática do diretório transitório `work` ao concluir o pipeline quando não houver arquivos pendentes

### Verificado

- Suíte de testes aprovada com 164 testes e 34 subtestes
- Cobertura global mantida em 95%, em conformidade com o `.coveragerc`

---

## [0.10.2] - 2026-10-23

### Modificado

- Definida cobertura mínima global de 95% no `.coveragerc`, fazendo o relatório falhar quando a meta não for atingida
- Documentada no README a meta de cobertura e a inclusão de desvios condicionais na aferição

### Removido

- Eliminadas definições duplicadas e inacessíveis de utilitários no módulo legado `app_com_swpc`

### Testado

- Ampliados os testes de datasets, leitura Parquet, treinamento LoRA/QLoRA, simulação e parser/gramática SWPC
- Cobertos caminhos de erro, configurações de dependências externas e relatórios da simulação com dependências simuladas

### Verificado

- Suíte completa: 158 testes e 34 subtestes aprovados
- Cobertura total confirmada em 95% pelo `coverage report`

---

## [0.10.1] - 2026-10-22

### Testado

- Cobertura total de testes aumentada de 76% para 85%, com 134 testes aprovados
- Ampliados os testes das CLIs de treinamento, tokenizer e geração XGrammar, incluindo opções, saídas e validações
- Adicionados testes para carregamento de estruturas SWPC e tratamento de manifests e adaptadores PEFT
- Exercitados os fluxos de simulação Ollama e Transformers/PEFT com dependências externas simuladas, sem downloads ou GPU
- Cobertos os caminhos de sucesso e erro da geração de gramática e da disponibilidade do Ollama

### Verificado

- `make test-cov-html`: 134 testes aprovados e relatório HTML de cobertura gerado
- Cobertura total confirmada em 85% pelo `coverage report`

---

## [0.10.0] - 2026-10-21

### Adicionado

- Integração oficial do **Coverage.py** para coleta e análise de cobertura de código nos testes automatizados (Issue #13)
- Arquivo de configuração `.coveragerc` padronizando branch coverage, inclusão de `src/` e exclusão de testes/ambientes virtuais
- Script unificado `run/test_coverage.sh` para execução da suíte, exibição de métricas no terminal e compilação do relatório HTML
- Dependências `coverage` e `pytest` adicionadas a `requirements.txt`
- Alvos `make test-pytest`, `make test-cov`, `make test-cov-html` e `make clean-cov` no `Makefile`
- Geração automática de relatórios HTML interativos em `htmlcov/` acessíveis via `htmlcov/index.html`

### Modificado

- Alvo `test-cov-html` no `Makefile` atualizado para direcionar a saída HTML para `htmlcov/` (em conformidade com o padrão do Coverage.py e `.gitignore`)
- Empacotador `make package` atualizado para ignorar a pasta `htmlcov/` e arquivos `.coverage*`
- Resolução de caminhos em `tests/test_simulation.py` para compatibilidade com symlinks de diretórios temporários no macOS

---

## [0.9.1] - 2026-10-20

### Adicionado

- Fine-tuning opcional com adaptadores PEFT LoRA e QLoRA (quantização 4-bit NF4), com parâmetros de rank, alpha, dropout, precisão e checkpointing configuráveis
- Continuidade real do fine-tuning PEFT entre rodadas, com retomada do adaptador anterior, divisão determinística treino/validação e métricas `eval_loss`/`eval_perplexity`
- Terminologia da pipeline corrigida para fine-tuning supervisionado (não implementa RL) e simulação ampliada com precisão, recall e F1 lexical de caracteres
- Simulação passou a executar snapshots, releases e `FINAL` com os adaptadores LoRA/QLoRA registrados nos manifestos, carregando o modelo-base via Transformers/PEFT; releases preservam a referência ao adaptador mais recente
- Dependências `peft` e `bitsandbytes` para treinamento LoRA/QLoRA e documentação de requisitos de GPU
- Arquivo JSON consolidado por execução da simulação, com as respostas e métricas de todos os modelos, salvo em `outputs/simulations/<YYYY_MM_DD_HH_MM_SS>.json`
- Módulo `src/asset_directories.py` para centralizar os nomes dos diretórios de recursos e dados em `assets/`
- Módulo `src/output_directories.py` para centralizar os nomes do diretório `outputs/` e de suas subpastas geradas pelas aplicações
- Alvos `make pycache` para remover `__pycache__` e `.pytest_cache`, e `make package` para gerar `packages/IA_LLAMA_<versão>.zip`

### Modificado

- Pipeline de treinamento dividido em módulos menores dentro de `src/app_ia/pipeline/`, com execução por `python -m src.app_ia.pipeline`
- Exportador de exemplos tokenizados renomeado para `src/app_ia/tokenized_example_exporter.py`
- Funções reutilizáveis de geração de datasets separadas na API `src/app_ia/dataset_builder.py`
- Configuração do pytest ampliada com descoberta de testes em `tests/`
- Organização dos pacotes e referências atualizada para separar o organizador em `src/app_organizer/` e as aplicações legadas em `src/app_legados/`
- Scripts shell das aplicações legadas movidos para `run/legacy/`, com caminhos de execução ajustados para o novo local
- README ampliado com instruções de execução pelo módulo Python e pelos scripts de `run/`, além dos caminhos e formatos dos dados exigidos pelo pipeline
- Scripts principais de `run/` configurados para chamar diretamente o Python do ambiente virtual; `make permissoes` agora cobre também os scripts em `run/legacy/`
- Documentação, scripts de execução e testes atualizados para os novos módulos e diretórios

### Removido

- Módulos e scripts antigos de treinamento e exportação tokenizada, sem fachadas de compatibilidade
- Duplicata legada de `app_xgrammar_swpc.py` em `src/app_ia/`

### Verificado

- Testes focados de pipeline, parser SWPC/RL, tokenizador e simulação
- CLIs do pipeline e do exportador tokenizado com `--help`
- Geração do JSON consolidado da simulação com nome datado e métricas detalhadas

## [0.9.0] - 2026-10-18

### Adicionado

- Processamento automático e sequencial de todos os arquivos `*.parquet` encontrados em `assets/parquet`, com ordenação determinística por nome
- Continuidade do treinamento por reforço entre os arquivos Parquet, utilizando a release anterior como base para cada nova etapa
- Publicação da release inicial como `RELEASE_1`, substituindo a nomenclatura genérica `release`
- Geração incremental de `RELEASE_2`, `RELEASE_3` e demais versões, uma para cada arquivo Parquet processado
- Publicação do modelo acumulado final no diretório `outputs/training_model/final/FINAL`
- Manifestos individuais para cada release e para o modelo `FINAL`, registrando origem, sequência e modelo base utilizado
- Snapshots intermediários para as etapas Parquet, com nomes como `parquet_01_snapshot`, `parquet_02_snapshot` e assim por diante
- Diretório de exemplo `assets/parquet/` com o arquivo [`exemplo_chines.parquet`](assets/parquet/exemplo_chines.parquet), contendo cinco registros em chinês nas colunas `text`, `category` e `language`
- Opção CLI `--parquet-dir` para informar uma pasta alternativa de arquivos Parquet
- Descoberta de `RELEASE_*` e `FINAL` pela aplicação de simulação comparativa em `src/app_simulation/simulation.py`
- Catálogo centralizado `outputs/training_model/ia_llama_models.txt`, preenchido na ordem de publicação com os nomes dos snapshots, releases e de `FINAL`

### Modificado

- `run_training_pipeline` passou a publicar releases durante todo o ciclo, em vez de gerar somente uma release ao final das rodadas ZIP
- Arquivos Parquet processados automaticamente não ficam limitados a 1000 registros; todos os registros válidos de cada arquivo são utilizados
- Geração de `Modelfile.FINAL` com referência à última release incremental
- Manifestos de release passaram a incluir `release_name`, `release_number` e a referência à release anterior
- Mantidos `Modelfile.release` e `release_manifest.json` como aliases de compatibilidade para consumidores legados
- O catálogo de modelos é zerado no início de cada execução do pipeline; snapshots, releases e `FINAL` publicados são registrados em linhas separadas
- A simulação passou a usar o catálogo para resolver os modelos a comparar, respeitando sua ordem e mantendo fallback de descoberta para estruturas legadas sem catálogo
- Defaults do banco SWPC padronizados em `assets/data/swpc_bnf_db.sqlite` nos fluxos de dataset, tokenização, exportação e parser legado
- Documentação atualizada em `README.md`, `docs/documentacoes/TRAINING_MODEL.md`, `docs/documentacoes/APP_SIMULATION.md`, `docs/documentacoes/Modelagem_Matematica.md` e nos diagramas PUML dos pipelines de treinamento e simulação
- Docstring principal de `training_pipeline.py` ampliada para descrever as etapas de preparação, fine-tuning opcional, publicação incremental, modelo `FINAL` e catálogo
- Biblioteca `pyarrow` instalada no ambiente virtual para leitura e criação dos arquivos Parquet de exemplo

### Testado

- Leitura do arquivo `exemplo_chines.parquet` com `ParquetReader`, incluindo detecção da coluna `text` e leitura dos cinco registros
- Suíte do leitor Parquet com sete testes aprovados
- Suíte do pipeline de treinamento com quinze testes aprovados
- Execução validada com múltiplos arquivos Parquet, produzindo `RELEASE_1`, `RELEASE_2`, `RELEASE_3` e `FINAL`
- Testes focados de treinamento e simulação para verificar ordem e conteúdo do catálogo, incluindo snapshots Parquet, releases, `FINAL`, catálogo vazio, referências ausentes e fallback legado
- Testes do caminho padrão do banco SQLite, confirmando `assets/data/swpc_bnf_db.sqlite`

## [0.8.0] - 2026-10-17

### Adicionado

- Módulo `src/app_ia/parquet_reader.py` com as classes `ParquetReader` e `ParquetFileInfo` para leitura em stream de arquivos Parquet via `pyarrow`, permitindo o processamento eficiente de datasets de grande porte (como arquivos de 23GB+) com baixo consumo de memória RAM
- Suporte a leitura de arquivos Parquet a partir de arquivo único, diretório ou listas de caminhos, com resolução automática da coluna de texto (`text`, `content`, `body`, etc.)
- Iterador de texto em stream (`iter_texts`) com suporte a paginação/lotes (`batch_size`), deslocamento (`offset`) e limite máximo (`max_records`)
- Função `build_training_dataset_from_parquet` e suporte a fonte Parquet em `src/app_ia/app_training_dataset.py` com novos argumentos CLI `--source-parquet` e `--parquet-text-column`
- Método `DatasetService.build_from_parquet` em `src/app_ia/services.py` para integração do leitor Parquet via API de serviços
- Integração de arquivos Parquet no pipeline de treinamento por rodadas de reforço (`train_round` e `run_training_pipeline`) em `src/app_ia/training_pipeline.py`
- Suporte ao formato nativo Parquet e a registros de texto direto (`text`) além de `messages` no motor de treinamento `FineTuningEngine` (`src/app_ia/training/engine.py`)
- Script de conveniência `run/app_parquet_dataset.sh` para geração rápida de dataset a partir de arquivos `.parquet`
- Dependência `pyarrow>=14.0.0` adicionada ao `requirements.txt`
- Seção "Treinamento a partir de arquivos Parquet" adicionada à documentação `docs/documentacoes/TRAINING_MODEL.md`
- Suíte completa de testes unitários para o leitor Parquet (`tests/test_parquet_reader.py`) e testes de integração em `tests/test_training_dataset.py` e `tests/test_model_training.py`

### Modificado

- Otimização do gerador de fine-tuning (`convert_jsonl_to_finetuning_dataset`) para escrita em stream linha a linha, reduzindo o uso de memória e compactando o JSON para economia de espaço em disco
- Rastreamento da origem dos dados nos metadados de snapshots (`source_type` e `source_file`), diferenciando entradas ZIP e Parquet
- Regras do `.gitignore` atualizadas para ignorar a pasta `assets/dataset/` e arquivos `*.parquet`

### Corrigido

- Resolução de conflitos de merge e limpeza de marcadores remanescentes em arquivos de documentação, scripts e testes

## [0.7.0] - 2026-10-09

### Adicionado

- Aplicação `src/app_simulation` para executar 100 frases fixas em cada snapshot e na release final
- Conjunto de 100 frases chinesas em `src/app_simulation/phrases.json`
- Descoberta automática dos `Modelfile`s em `outputs/training_model/snapshots` e `outputs/training_model/release`
- Execução dos modelos publicados via Ollama com tags temporárias isoladas por execução
- Pontuação individual por frase baseada na cobertura de caracteres chineses da resposta
- Classificação de resultados acima e abaixo de um limiar configurável
- Tabela comparativa com quantidade analisada, resultados acima/abaixo, média e melhor modelo
- Persistência dos resultados em JSON, `manifest.json`, `summary.txt` e `comparison_summary.txt`
- Documentação dedicada do simulador em `APP_SIMULATION.md`
- Documentação ampliada de treinamento, configuração e fórmulas matemáticas em `TRAINING.md`

### Modificado

- Padronização do pipeline atual para Llama 3
- Uso de `llama3:8b` como modelo base nos artefatos Ollama
- Uso de `meta-llama/Meta-Llama-3-8B` como modelo padrão no fine-tuning via Transformers
- Atualização do `README.md`, `TRAINING_MODEL.md` e `TRAINING.md` para refletir os caminhos e comandos atuais
- Atualização dos caminhos de saída para `outputs/training_model` e `outputs/simulation`
- Inclusão da simulação comparativa no fluxo documentado após a publicação dos modelos

### Corrigido

- Remoção das referências obsoletas a `llama3.1`, TinyLlama e `assets/training` na documentação atual
- Identificação clara do melhor modelo por média de pontuação na execução da simulação

## [0.6.0] - 2026-09-25

### Adicionado

- Ampliação da cobertura de testes unitários para o pipeline de treinamento, organização de pastas, geração de datasets e validação SWPC/RL
- Criação do relatório de cobertura da issue 8 em `docs/testes/relatorio_cobertura_issue_8.md`
- Suporte para passar o caractere Hanzi via argumento no script `run/app_xgrammar_swpc.sh`

### Modificado

- Ajuste no fluxo de execução do parser XGrammar para aceitar entradas customizadas de caracteres Hanzi sem depender de valores fixos no script
- Reforço da validação de regressão para os testes de dataset, organização de arquivos e parser SWPC

## [0.5.0] - 2026-09-21

### Modificado

- Organiza as etapas de treinamento para gerar artefatos intermediários (`snapshot`) e um artefato final (`release`), preservando a origem dos dados
- Adiciona a estrutura de diretórios para entrada de dados, saída do treinamento e artefatos gerados
- O treinamento é realizado em etapas por reforço.

## [0.4.0] - 2026-09-19

### Adicionado

- Suite de testes unitários para a aplicação `app_training_dataset.py` com cobertura de casos de uso e validação de resultados
- Implementação de testes para a geração do dataset SWPC e do dataset de fine-tuning
- Script `organizar_pasta_de_treinamento.py` para organizar os arquivos do THUCNews1 em lotes `dt1`, `dt2`, `dt4`, `dt8`, `dt16` e `dt32`, com nomes sequenciais em formato `000001.txt`, `000002.txt`, ... e sem subpastas internas
- Compactação automática dos lotes em arquivos ZIP (`dt1.zip`, `dt2.zip`, etc.) na pasta `THUCNews1_training`, preservando a fonte original de dados
- Validação da organização com contagens finais corretas: 1000, 2000, 4000, 8000, 16000 e 32000 arquivos por lote, respectivamente
- Pipeline de treinamento por reforço em etapas, executado sobre os ZIPs de treino em `assets/data_training`: limpeza do workspace, extração dos arquivos `.txt` por rodada (`dt1` a `dt32`), geração de datasets e métricas por lote, publicação de snapshots intermediários em `training_model/snapshots` e a criação do artefato final de release em `training_model/release` para uso em Ollama

## [0.3.0] - 2026-09-14

### Adicionado

- Criação da aplicação `src/app_ia/app_training_dataset.py` para gerar um dataset a partir dos arquivos em `assets/training`
- Implementação de análise de tokens chineses com mapeamento para componentes SWPC usando o banco SQLite existente
- Geração de arquivo JSONL estruturado em `outputs/training_dataset_swpc.jsonl`
- Geração de resumo estatístico em `outputs/training_dataset_swpc_summary.json`
- Conversão automática do JSONL para um dataset de fine-tuning de LLM em formato de mensagens em `outputs/llm_finetuning_dataset.jsonl`
- Suporte a execução com parâmetros opcionais como `--max-files`, `--output-jsonl`, `--output-summary` e `--output-finetuning`

### Verificado

- Validação da aplicação com execução bem-sucedida, gerando dataset SWPC e dataset de fine-tuning a partir dos arquivos de treinamento disponíveis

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
