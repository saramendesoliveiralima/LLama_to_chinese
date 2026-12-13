Versão 0.17.0 (2026-12-13): Versão final, contemplando os dois projetos realizados.

Versão 0.16.0 (2026-12-08): migra P01-P12 do notebook `experimento_ultimo.ipynb` para módulos executáveis, incorpora e audita os dados P11/P12 e os 76 itens DRAFT XS-BNF v0.1, adiciona preparação e treino dos pilotos P04-P12, consolida avaliação comparativa com livre/XGrammar, métricas Wilson/McNemar, empacotamento e backup remoto, cria carregador NF4 do Llama 3 e atualiza os arquivos de autores e contribuidores.

Versão 0.15.0 (2026-11-24): integra o modelo puro `llama3:9b` como baseline das simulações, valida modelos disponíveis no Ollama pela API HTTP, substitui a execução por processo pela API REST de geração, adiciona a documentação e o esquema SQL do banco SWPC/SWWC e publica dez exemplos tokenizados com índice em `outputs/tokenized/`.

Versão 0.14.0 (2026-11-18): atualiza e consolida a base morfológica SWPC/SWWC (v2.2) no banco SQLite, corrigindo a ordenação sequencial de componentes em mais de 2.000 caracteres, restaurando 39 caracteres ausentes (totalizando 3.869 Hanzi únicos), integrando arquivos-fonte brutos em `assets/data/raw/` e introduzindo script automatizado de ingestão e migração.

Versão 0.13.0 (2026-11-07): reduz para três snapshots intermediários (`dt1`, `dt2` e `dt3`), seguidos pelas releases e pela versão final `FINAL`.

Versão 0.12.1 (2026-11-03): ajusta os tamanhos dos lotes de treinamento para `dt1` a `dt5`, com 25, 50, 100, 200 e 400 arquivos, respectivamente.

Versão 0.12.0 (2026-10-31): adiciona a opção `--publish-ollama` para registrar modelos treinados de snapshots, releases e versão FINAL no Ollama, e permite simular modelos já registrados sem recriá-los. Reorganiza as rodadas de treinamento em `dt1` a `dt5`, com lotes de 50, 100, 200, 400 e 800 arquivos.

Versão 0.11.0 (2026-10-27): otimiza o ciclo de vida dos arquivos de treinamento, eliminando duplicações redundantes entre as pastas work e snapshots (economia imediata de ~1,29 GB); adiciona suporte à exportação de datasets em Parquet comprimido (snappy, zstd, gzip) e utilitário de benchmark comparativo com JSONL; introduz política de descarte de temporários de staging pós-rodada via pipeline e CLI.

Versão 0.10.2 (2026-10-23): amplia os testes de datasets, Parquet, treinamento, simulação e SWPC; estabelece cobertura mínima de 95% e confirma a meta com 158 testes e 34 subtestes aprovados.

Versão 0.10.1 (2026-10-22): amplia a suíte de testes para CLIs, tokenizer, geração XGrammar, pipeline e simulação PEFT/Ollama; alcança 85% de cobertura total com 134 testes aprovados.

Versão 0.10.0 (2026-10-21): integra o Coverage.py para relatórios de cobertura de testes em HTML e terminal, padroniza a configuração com .coveragerc e adiciona novos alvos de teste e cobertura ao Makefile.

Versão 0.9.1 (2026-10-20): centraliza os diretórios de assets e outputs, reorganiza o pipeline e as aplicações legadas, documenta a execução via Python e scripts de run, e salva os resultados completos das simulações em JSON com data e hora.

Versão 0.9.0 (2026-10-18): adiciona treinamento incremental com arquivos Parquet, releases numeradas e publicação do modelo FINAL. Introduz um catálogo de modelos para a simulação e padroniza o banco SWPC em assets/data.

Versão 0.8.0 (2026-10-17): adiciona leitura de Parquet em fluxo, geração de datasets e integração dessas fontes ao pipeline de treinamento. Inclui suporte ao fine-tuning com datasets Parquet e testes dedicados.

Versão 0.7.0 (2026-10-09): introduz a simulação comparativa de modelos Ollama com frases chinesas, pontuação por cobertura de caracteres e relatórios de resultados.

Versão 0.6.0 (2026-09-25): amplia os testes do projeto e permite informar o caractere Hanzi diretamente ao script de geração com XGrammar.

Versão 0.5.0 (2026-09-21): organiza o treinamento em etapas e passa a gerar snapshots intermediários e uma release final, preservando a origem dos dados.

Versão 0.4.0 (2026-09-19): adiciona testes para geração de datasets e um organizador que separa os textos em lotes ZIP para as rodadas de treinamento.

Versão 0.3.0 (2026-09-14): cria a geração de datasets JSONL com análise SWPC, resumos estatísticos e conversão para o formato de fine-tuning.

Versão 0.2.1 (2026-09-10): melhora a resolução do banco SQLite e o tratamento de respostas estruturadas, além de refinar prompts e ampliar o limite de tokens do Ollama.

Versão 0.2.0 (2026-09-09): estabelece a configuração inicial do Makefile, scripts de execução e documentação teórica sobre XGrammar e Ollama local.

Versão 0.1.0 (2026-08-29): estabelece a estrutura inicial do projeto, configura o ambiente Python e introduz o parser baseado em XGrammar e o acesso ao banco SWPC.

Versão 0.0.0 (2026-08-27): registra as primeiras ideias e protótipos das aplicações app_sem e app_com.
