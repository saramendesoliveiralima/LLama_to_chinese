# Pipeline de fine-tuning supervisionado com ZIPs de treino

Este documento descreve a preparação supervisionada de datasets e o fine-tuning causal opcional do modelo Llama com adaptadores LoRA/QLoRA. Apesar dos nomes históricos de algumas pastas/artefatos, o fluxo **não implementa aprendizado por reforço**: não há política, função de recompensa ou atualização por feedback.

## Visão geral

O pipeline lê os arquivos ZIP armazenados em `assets/data_training`, extraindo os arquivos `.txt` de cada lote para treinamento em rodadas sucessivas.

As rodadas executadas são:

- `dt1`
- `dt2`
- `dt3`
- `dt4`
- `dt5`

Cada rodada representa um conjunto de arquivos de treino com a quantidade correspondente:

- `dt1` -> 50 arquivos
- `dt2` -> 100 arquivos
- `dt3` -> 200 arquivos
- `dt4` -> 400 arquivos
- `dt5` -> 800 arquivos

O pipeline preserva a origem dos dados e publica snapshots e releases. Sem
`--train-model`, somente prepara e publica artefatos; não altera pesos de
modelo. Com essa opção, realiza fine-tuning supervisionado.

## Estrutura de diretórios

### Origem dos dados

A pasta de entrada contém os ZIPs por rodada:

```text
assets/data_training/
├── dt1.zip
├── dt2.zip
├── dt3.zip
├── dt4.zip
└── dt5.zip
```

### Diretório de saída do treinamento

Os artefatos do pipeline são gerados em:

```text
outputs/training_model/
├── ia_llama_models.txt
├── work/
│   ├── dt1/
│   ├── dt2/
│   ├── dt3/
│   ├── dt4/
│   ├── dt5/
│   ├── dt1_dataset.jsonl
│   ├── dt2_dataset.jsonl
│   ├── ...
│   ├── dt1_summary.json
│   └── ...
├── snapshots/
│   ├── dt1_snapshot/
│   ├── dt2_snapshot/
│   ├── dt3_snapshot/
│   ├── dt4_snapshot/
│   └── dt5_snapshot/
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

A partir de `dt2`, o pipeline não reinicia do zero: no caminho Transformers/PEFT,
carrega o adaptador treinável da rodada imediatamente anterior e continua sua
otimização com os dados da rodada atual. Os snapshots continuam preservando uma
cópia do adaptador correspondente a cada etapa. Quando uma execução começa em
uma rodada posterior, o pipeline procura a snapshot treinada anterior existente
e a usa como ponto de continuação. Iniciar por `dt1` limpa o workspace e começa
uma nova sequência.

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
└── 000050.txt
```

### 3) Modelos-base e continuidade entre rodadas

Os Modelfiles descrevem a publicação Ollama, enquanto o fine-tuning supervisionado
é executado pelo Transformers/PEFT. Com `--train-model`, a primeira rodada
carrega `--base-model` e cria um adaptador LoRA/QLoRA. Cada rodada seguinte
carrega esse adaptador com `is_trainable=True` e continua o ajuste; não cria um
adaptador independente. A release/FINAL identifica o adaptador da última
rodada, que já contém as atualizações anteriores.

A decisão da base de publicação Ollama é resolvida automaticamente por
`resolve_round_source_model()`, que prioriza:

1. o snapshot imediatamente anterior;
2. o artefato de release, se já existir;
3. o modelo base inicial, como fallback.

### 4) Fine-tuning supervisionado e avaliação

O ajuste usa Transformers, Datasets e PEFT, com loss causal supervisionada sobre
exemplos `system/user/assistant` gerados a partir da análise do dataset. LoRA
(padrão) mantém o modelo
base e treina adaptadores; QLoRA carrega o modelo-base quantizado em 4 bits
NF4, com double quantization, e também treina adaptadores. Os arquivos PEFT e
`training_manifest.json` ficam em `snapshots/<rodada>_snapshot/checkpoint/`.
Por padrão, 10% dos exemplos de cada rodada são reservados deterministicamente
para validação (`--eval-split-ratio 0.1`, `--seed 42`). O `Trainer` avalia ao
fim de cada época e o manifesto registra `eval_loss`, `eval_perplexity`, número
de exemplos de treino e validação. Para datasets com apenas um exemplo, o treino
ocorre sem validação; datasets vazios são recusados. Essa avaliação mede
previsão dos alvos supervisionados, não acurácia SWPC independente.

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

As opções `--eval-split-ratio` e `--seed` controlam a validação. Para continuar
uma execução anteriormente iniciada, selecione uma rodada posterior cujo
snapshot PEFT anterior ainda esteja presente; por exemplo, `--rounds dt2`
procura o adaptador treinado em `dt1_snapshot`.

QLoRA exige Linux, CUDA, GPU NVIDIA e `bitsandbytes`; se CUDA não estiver
disponível, o treinamento falha com uma mensagem explícita. A precisão `auto`
usa bf16 quando suportado pela GPU, caso contrário fp16 em CUDA e fp32 em CPU.
É possível substituir a lista de camadas padrão (projeções comuns de atenção e
MLP em Llama) usando `--lora-target-modules nome1 nome2`. O checkpoint gerado
é um adaptador, não uma cópia completa do modelo. O `app_simulation` carrega
esse adaptador com Transformers/PEFT e o modelo-base declarado no manifesto.
Criar um modelo Ollama nativo a partir desse adaptador/exportá-lo para GGUF não
é feito por esta pipeline.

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
python3 -m src.app_ia.pipeline --rounds dt1 dt3 dt5
```

## Uso dos modelos na simulação e no Ollama

O `app_simulation` usa diretamente o adaptador PEFT em snapshots/releases/FINAL
treinados com `--train-model`, a menos que tenham sido registrados no Ollama com
`--publish-ollama`. Para artefatos sem adaptador, usa os Modelfiles via Ollama.
Os Modelfiles, por si só, não incorporam pesos PEFT.

### Publicar snapshots, releases e FINAL treinados no Ollama

Para registrar cada snapshot, cada release (inclusive as criadas após arquivos
Parquet) e o FINAL no Ollama, execute com `--train-model --publish-ollama`:

```bash
python3 -m src.app_ia.pipeline \
  --train-model \
  --publish-ollama \
  --base-model meta-llama/Meta-Llama-3-8B
```

O pipeline mescla cada adaptador PEFT com o modelo-base, grava temporariamente
os pesos Safetensors completos e os importa com `ollama create --experimental`.
Depois, remove a exportação temporária e cria tags distintas para releases e
FINAL com `ollama cp`, sem misturar esses artefatos às pastas de snapshots. As
tags geradas são registradas nos manifestos e usadas diretamente pela
simulação, sem recriar o modelo a cada execução:

```text
swpc-reinforcement-model:dt1
swpc-reinforcement-model:dt2
...
swpc-reinforcement-model:release_1
swpc-reinforcement-model:parquet_01
swpc-reinforcement-model:release_2
swpc-reinforcement-model:final
```

Esse modo requer o Ollama em execução, suporte local à opção
`ollama create --experimental` e espaço/memória para mesclar e importar o modelo
completo em cada snapshot. É opcional; sem `--publish-ollama`, adaptadores
treinados continuam sendo avaliados via Transformers/PEFT.

### Registrar um modelo preparado no Ollama

Para artefatos preparados sem `--train-model`, registre a release publicada
mais recente no diretório `releases/`:

```bash
ollama create swpc-reinforcement-model:release -f outputs/training_model/releases/RELEASE_1/Modelfile.RELEASE_1
```

Para testar um snapshot intermediário, use o Modelfile do snapshot
correspondente:

```bash
ollama create swpc-reinforcement-model:dt5 -f outputs/training_model/snapshots/dt5_snapshot/Modelfile.dt5.snapshot
```

As releases ficam em `releases/`; snapshots ficam em `snapshots/`. Uma release
é publicada após as rodadas ZIP e uma nova release é publicada após cada
arquivo Parquet processado. O pipeline não grava releases dentro de snapshots.
Com `--publish-ollama`, use diretamente as tags listadas nos manifestos com
`ollama run`; releases e snapshots já foram registrados pelo pipeline.

### 2) Executar o modelo localmente

```bash
ollama run swpc-reinforcement-model:release
```

Ou, para uma rodada específica:

```bash
ollama run swpc-reinforcement-model:dt5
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

Para rodar as etapas de fine-tuning supervisionado (`dt1`, `dt2`, etc.) consumindo diretamente do Parquet:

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
  -> Preparando execução do fine-tuning supervisionado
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
