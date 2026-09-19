# Pipeline de treinamento por reforço com ZIPs de treino

Este documento descreve o fluxo de treinamento implementado para processar os arquivos de treino organizados em ZIPs e gerar snapshots e artefatos de release para uso com Ollama.

## Visão geral

O pipeline lê os arquivos ZIP armazenados em `assets/data_training`, extraindo os arquivos `.txt` de cada lote para treinamento em rodadas sucessivas.

As rodadas executadas são:

- `dt1`
- `dt2`
- `dt4`
- `dt8`
- `dt16`
- `dt32`

Cada rodada representa um conjunto de arquivos de treino com a quantidade correspondente:

- `dt1` -> 1000 arquivos
- `dt2` -> 2000 arquivos
- `dt4` -> 4000 arquivos
- `dt8` -> 8000 arquivos
- `dt16` -> 16000 arquivos
- `dt32` -> 32000 arquivos

O objetivo é treinar em etapas, preservando a origem dos dados e publicando artefatos intermedários (`snapshot`) e um artefato final (`release`).

## Estrutura de diretórios

### Origem dos dados

A pasta de entrada contém os ZIPs por rodada:

```text
assets/data_training/
├── dt1.zip
├── dt2.zip
├── dt4.zip
├── dt8.zip
├── dt16.zip
└── dt32.zip
```

### Diretório de saída do treinamento

Os artefatos do pipeline são gerados em:

```text
training_model/
├── work/
│   ├── dt1/
│   ├── dt2/
│   ├── dt4/
│   ├── dt8/
│   ├── dt16/
│   ├── dt32/
│   ├── dt1_dataset.jsonl
│   ├── dt2_dataset.jsonl
│   ├── ...
│   ├── dt1_summary.json
│   └── ...
├── snapshots/
│   ├── dt1_snapshot/
│   ├── dt2_snapshot/
│   ├── dt4_snapshot/
│   ├── dt8_snapshot/
│   ├── dt16_snapshot/
│   └── dt32_snapshot/
└── release/
    ├── Modelfile.release
    └── release_manifest.json
```

## Fases do pipeline

### 1) Limpeza do workspace

Antes de cada rodada, a pasta de trabalho `training_model/work` é limpa para evitar poluição entre execuções.

Isso garante que cada rodada comece em um ambiente limpo e isolado.

### 2) Extração dos arquivos TXT do ZIP

Para cada rodada, o script:

- localiza o ZIP correspondente (`dt1.zip`, `dt2.zip`, etc.)
- abre o arquivo ZIP
- extrai somente os arquivos `.txt`
- salva os arquivos em uma pasta temporária da rodada

Exemplo:

```text
training_model/work/dt1/
├── 000001.txt
├── 000002.txt
├── ...
└── 001000.txt
```

### 3) Geração do dataset de treinamento

Os arquivos extraídos são processados usando a lógica já existente em `src/app_ia/app_training_dataset.py`.

Cada rodada gera:

- um `dataset_jsonl` para o lote
- um `summary.json` com métricas estatísticas do lote

As métricas incluem:

- arquivos processados
- total de caracteres
- total de caracteres chineses
- total de tokens SWPC mapeados
- número de registros gerados

### 4) Publicação do snapshot

Ao final de cada rodada, o pipeline copia os artefatos para a pasta de snapshot:

```text
training_model/snapshots/dt1_snapshot/
├── dt1_dataset.jsonl
├── dt1_summary.json
├── dt1_snapshot_manifest.json
├── Modelfile.dt1.snapshot
└── ...
```

Esses snapshots servem como artefatos intermediários, preservando o estado de cada rodada em evolução.

### 5) Release final

Quando todas as rodadas forem executadas, o pipeline gera o artefato final de release em:

```text
training_model/release/
├── Modelfile.release
└── release_manifest.json
```

Esse artefato representa a última etapa do processo e pode ser usado como base para upload ou carregamento em Ollama.

## Execução do pipeline

A execução principal está em:

- `src/app_ia/app_model_training.py`
- `src/app_model_training.py`

### Executar uma rodada específica

```bash
python3 src/app_model_training.py --rounds dt1
```

### Executar todas as rodadas

```bash
python3 src/app_model_training.py
```

### Executar somente determinadas rodadas

```bash
python3 src/app_model_training.py --rounds dt1 dt4 dt8
```

## Como usar o modelo treinado no Ollama

Após a execução do pipeline, os artefatos prontos para uso ficam em `training_model/release/` e também em cada snapshot em `training_model/snapshots/`.

### 1) Registrar o modelo no Ollama

Para carregar a versão final do release:

```bash
ollama create swpc-reinforcement-model:release -f training_model/release/Modelfile.release
```

Se quiser testar uma rodada intermediária, basta usar o Modelfile do snapshot correspondente:

```bash
ollama create swpc-reinforcement-model:dt8 -f training_model/snapshots/dt8_snapshot/Modelfile.dt8.snapshot
```

### 2) Executar o modelo localmente

```bash
ollama run swpc-reinforcement-model:release
```

Ou, para uma rodada específica:

```bash
ollama run swpc-reinforcement-model:dt8
```

### 3) Exemplo de uso

```text
> Escreva uma frase curta em chinês com estrutura SWPC válida.
```

O modelo responderá usando o template configurado no `Modelfile`, com temperatura baixa e foco em respostas estruturadas.

## Observações importantes

- A origem original dos dados não deve ser alterada.
- Os ZIPs em `assets/data_training` são a fonte de entrada do treinaemnto.
- O workspace de treinamento é limpo a cada rodada para evitar arquivos antigos e inconsistentes.
- O arquivo `Modelfile` gerado é compatível com o uso em Ollama.

## Saída esperada no terminal

Durante a execução, o pipeline imprime logs com o passo atual e métricas relevantes, por exemplo:

```text
[14:02:21] PIPELINE INICIADO
  -> Preparando execução do treinamento por reforço
  - source_dir: .../assets/data_training
  - output_dir: .../training_model

[14:02:22] ARQUIVOS EXTRAÍDOS
  -> Arquivos TXT prontos para treinamento em dt1
  - arquivos_extraidos: 1000

[14:02:28] MÉTRICAS DO DATASET
  -> Resumo da rodada dt1
  - arquivos_processados: 1000
  - total_chars: 969490
  - total_chinese_tokens: 798409
  - total_swpc_mapped_tokens: 791470
```

Esses logs servem para acompanhar o progresso do treinamento de maneira clara e facilmente auditável.
