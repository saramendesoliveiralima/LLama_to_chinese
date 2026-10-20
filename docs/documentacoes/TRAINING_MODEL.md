# Pipeline de treinamento por reforço com ZIPs de treino

Este documento descreve o fluxo de treinamento Llama 3 implementado para processar os arquivos de treino organizados em ZIPs e, em seguida, os arquivos Parquet de `assets/parquet`, gerando snapshots e releases incrementais para uso com Ollama.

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
outputs/training_model/
├── ia_llama_models.txt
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
├── releases/
│   ├── RELEASE_1/
│   ├── RELEASE_2/
│   └── ...
└── final/
    └── FINAL/
        ├── Modelfile.FINAL
        └── FINAL_manifest.json
```

Os arquivos Parquet são descobertos automaticamente, em ordem alfabética. A
release que antes era publicada como `release` passa a ser `RELEASE_1`.
Cada Parquet processado de forma incremental gera a próxima release
(`RELEASE_2`, `RELEASE_3`, ...). Depois do último arquivo, o modelo acumulado é
publicado como `FINAL`.

`ia_llama_models.txt` é o catálogo central dos artefatos publicados. O pipeline
o zera no início de cada execução e acrescenta uma linha para cada snapshot,
release e `FINAL` publicados. As linhas contêm nomes como `dt1_snapshot`,
`RELEASE_1` e `FINAL`, na ordem de publicação.

## Fases do pipeline

### 1) Reset inicial do workspace

A pasta `outputs/training_model` inteira é limpa antes da primeira rodada,
quando o processo começa pelo lote `dt1`. Em todas as execuções, o catálogo
`ia_llama_models.txt` é truncado antes do processamento, incluindo execuções
iniciadas por outra rodada.

Esse reset inicial garante que o ambiente de treinamento comece em um estado
limpo, sem snapshots, releases, `FINAL` ou outros artefatos antigos.

A partir de `dt2`, o pipeline não reinicia do zero: ele reutiliza o snapshot da rodada anterior como base de continuidade para o próximo ciclo de treinamento.

### 2) Extração dos arquivos TXT do ZIP

Para cada rodada, o script:

- localiza o ZIP correspondente (`dt1.zip`, `dt2.zip`, etc.)
- abre o arquivo ZIP
- extrai somente os arquivos `.txt`
- salva os arquivos em uma pasta temporária da rodada

Exemplo:

```text
outputs/training_model/work/dt1/
├── 000001.txt
├── 000002.txt
├── ...
└── 001000.txt
```

### 3) Modelos-base e continuidade entre rodadas

Os artefatos de publicação do pipeline seguem a sequência de snapshots/releases
Ollama e usam `resolve_round_source_model()` para referenciar a etapa anterior.
O fine-tuning com Transformers é opcional e separado dessa publicação: quando
`--train-model` é informado, cada rodada carrega o `--base-model` configurado e
salva seu próprio adaptador LoRA/QLoRA no checkpoint dessa rodada. Os adaptadores
não são encadeados automaticamente entre rodadas e não substituem os modelos
base referenciados pelos Modelfiles Ollama.

A decisão da base de publicação Ollama é resolvida automaticamente por
`resolve_round_source_model()`, que prioriza:

1. o snapshot imediatamente anterior;
2. o artefato de release, se já existir;
3. o modelo base inicial, como fallback.

### 4) Fine-tuning opcional com LoRA e QLoRA

O ajuste real usa Transformers, Datasets e PEFT. LoRA (padrão) mantém o modelo
base e treina adaptadores; QLoRA carrega o modelo-base quantizado em 4 bits
NF4, com double quantization, e também treina adaptadores. Os arquivos PEFT e
`training_manifest.json` ficam em `snapshots/<rodada>_snapshot/checkpoint/`.

Exemplo LoRA:

```bash
python -m src.app_ia.pipeline \
  --rounds dt1 \
  --train-model \
  --base-model meta-llama/Meta-Llama-3-8B \
  --finetuning-method lora \
  --lora-rank 8 \
  --lora-alpha 16 \
  --lora-dropout 0.05 \
  --training-precision auto
```

Exemplo QLoRA:

```bash
python -m src.app_ia.pipeline \
  --rounds dt1 \
  --train-model \
  --base-model meta-llama/Meta-Llama-3-8B \
  --finetuning-method qlora \
  --lora-rank 16 \
  --lora-alpha 32
```

QLoRA exige Linux, CUDA, GPU NVIDIA e `bitsandbytes`; se CUDA não estiver
disponível, o treinamento falha com uma mensagem explícita. A precisão `auto`
usa bf16 quando suportado pela GPU, caso contrário fp16 em CUDA e fp32 em CPU.
É possível substituir a lista de camadas padrão (projeções comuns de atenção e
MLP em Llama) usando `--lora-target-modules nome1 nome2`. O checkpoint gerado
é um adaptador, não uma cópia completa do modelo. Os Modelfiles de publicação
Ollama ainda apontam para seu modelo base e não carregam automaticamente os
adaptadores; essa etapa de integração/exportação é independente.

### 5) Geração do dataset de treinamento

Os arquivos extraídos são processados usando a lógica compartilhada em `src/app_ia/dataset_builder.py`; a CLI independente para gerar datasets está em `src/app_legados/app_training_dataset.py`.

Cada rodada gera:

- um `dataset_jsonl` para o lote
- um `summary.json` com métricas estatísticas do lote

As métricas incluem:

- arquivos processados
- total de caracteres
- total de caracteres chineses
- total de tokens SWPC mapeados
- número de registros gerados

### 5) Publicação do snapshot

Ao final de cada rodada, o pipeline copia os artefatos para a pasta de snapshot:

```text
outputs/training_model/snapshots/dt1_snapshot/
├── dt1_dataset.jsonl
├── dt1_summary.json
├── dt1_snapshot_manifest.json
├── Modelfile.dt1.snapshot
└── ...
```

Esses snapshots servem como artefatos intermediários, preservando o estado de cada rodada em evolução e permitindo que a próxima etapa continue a partir do modelo já refinado.

### 6) Releases incrementais e modelo FINAL

Após as rodadas ZIP, o pipeline gera `RELEASE_1`. Em seguida, cada arquivo
`*.parquet` em `assets/parquet` é usado como uma nova etapa de treinamento,
continuando a partir da release anterior. Quando todos os arquivos forem
processados, o pipeline gera:

```text
outputs/training_model/final/FINAL/
├── Modelfile.FINAL
└── FINAL_manifest.json
```

Cada release também mantém `Modelfile.release` e `release_manifest.json` como
aliases de compatibilidade para consumidores antigos. Para executar apenas uma
fonte Parquet explicitamente, use `--source-parquet`; esse modo preserva a
execução de uma única rodada e não faz a descoberta automática da pasta.

## Execução do pipeline

A execução principal está em:

- `src/app_ia/training_pipeline.py` (API de treinamento)
- `src/app_ia/pipeline/` (implementação e interface de linha de comando)
- `src/app_ia/pipeline/` (interface de linha de comando)

### Executar uma rodada específica

```bash
python3 -m src.app_ia.pipeline --rounds dt1
```

### Executar todas as rodadas em sequência incremental

```bash
python3 -m src.app_ia.pipeline
```

### Executar somente determinadas rodadas

```bash
python3 -m src.app_ia.pipeline --rounds dt1 dt4 dt8
```

## Como usar o modelo treinado no Ollama

Após a execução do pipeline, os artefatos prontos para uso ficam em `outputs/training_model/release/` e também em cada snapshot em `outputs/training_model/snapshots/`.

### 1) Registrar o modelo no Ollama

Para carregar a versão final do release:

```bash
ollama create swpc-reinforcement-model:release -f outputs/training_model/release/Modelfile.release
```

Se quiser testar uma rodada intermediária, basta usar o Modelfile do snapshot correspondente:

```bash
ollama create swpc-reinforcement-model:dt8 -f outputs/training_model/snapshots/dt8_snapshot/Modelfile.dt8.snapshot
```

### 2) Executar o modelo localmente

```bash
ollama run swpc-reinforcement-model:release
```

Ou, para uma rodada específica:

```bash
ollama run swpc-reinforcement-model:dt8
```

## Comparação entre snapshots e release

Depois de publicar os modelos, a aplicação de simulação executa as mesmas 100
frases em cada snapshot e na release:

```bash
python3 -m src.app_simulation.simulation
```

Os resultados completos ficam em `outputs/simulations/<data_hora>.json`, por
exemplo `outputs/simulations/2026_10_19_08_30_45.json`. O arquivo reúne as
respostas e métricas de todas as frases e modelos. Os relatórios separados por
modelo, `manifest.json` e `summary.txt` também ficam em
`outputs/simulations/<timestamp>/`, e `comparison_summary.txt` contém o resumo
mais recente.

### 3) Exemplo de uso

```text
> Escreva uma frase curta em chinês com estrutura SWPC válida.
```

O modelo responderá usando o template configurado no `Modelfile`, com temperatura baixa e foco em respostas estruturadas.

## Treinamento a partir de arquivos Parquet

Além dos arquivos ZIP contendo `.txt`, o pipeline suporta nativamente a leitura e treinamento com arquivos Parquet de grande porte (por exemplo, datasets disponibilizados em `assets/dataset/*.parquet`).

### 1) Gerar dataset SWPC a partir de arquivo Parquet

Você pode gerar os arquivos de dataset JSONL e fine-tuning diretamente de um arquivo Parquet usando o script auxiliar:

```bash
./run/legacy/app_parquet_dataset.sh assets/dataset/corpus_20.parquet --max-files 1000
```

Ou diretamente via Python:

```bash
python3 -m src.app_legados.app_training_dataset \
  --source-parquet assets/dataset/corpus_20.parquet \
  --max-files 1000
```

### 2) Executar as rodadas do pipeline com Parquet

Para rodar as rodadas de reforço (`dt1`, `dt2`, etc.) consumindo diretamente do Parquet:

```bash
python3 -m src.app_ia.pipeline \
  --source-parquet assets/dataset/corpus_20.parquet \
  --rounds dt1 dt2
```

O leitor `ParquetReader` utiliza leitura em stream (`iter_batches`) via `pyarrow`, garantindo baixo consumo de memória RAM mesmo com arquivos de vários gigabytes.

## Observações importantes

- A origem original dos dados não deve ser alterada.
- Os ZIPs em `assets/data_training` ou Parquets em `assets/dataset/` são as fontes de entrada do treinamento.
- Apenas a primeira rodada limpa o workspace de treinamento; as rodadas seguintes preservam e valorizam o progresso anterior.
- O arquivo `Modelfile` gerado é compatível com o uso em Ollama.
- O estado da rodada anterior fica registrado em snapshots, o que facilita reprocessamento, diagnóstico e continuidade incremental do treinamento.

## Saída esperada no terminal

Durante a execução, o pipeline imprime logs com o passo atual, a base do modelo e métricas relevantes. Um exemplo típico é:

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
