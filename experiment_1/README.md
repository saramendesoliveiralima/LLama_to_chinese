# LLama_to_chinese — Configuração e Execução Local

Este repositório reúne ferramentas para analisar e gerar textos e caracteres
chineses com informações SWPC (Spatial/Structural Writing of Chinese
Characters) e gramáticas formais EBNF/BNF. Inclui um pipeline de preparação de
datasets, fine-tuning supervisionado opcional com LoRA/QLoRA e publicação de
snapshots/releases, um experimento comparativo via Ollama e experimentos legados
com Ollama e XGrammar.

---

## Sumário

- [Início rápido](#início-rápido)
- [Pré-requisitos gerais](#pré-requisitos-gerais)
- [Instalação do ambiente](#guia-de-primeira-execução-por-sistema-operacional)
- [Pipeline de treinamento](#pipeline-de-treinamento)
- [Experimento comparativo](#experimento-comparativo)
- [Experimentos legados](#como-executar-os-experimentos)
- [Testes automatizados](#testes-automatizados)
- [Cobertura de código](#cobertura-de-código-coveragepy)
- [Variáveis de ambiente](#variáveis-de-ambiente-úteis)
- [Solução de problemas](#resolução-de-problemas-comuns-troubleshooting)
- [Créditos e autoria](#créditos-e-autoria)

## Início rápido

Os comandos abaixo executam o fluxo completo a partir da raiz do repositório:
organizam os textos em lotes, treinam os adaptadores LoRA ou QLoRA e comparam
os modelos publicados. Antes, crie o ambiente `.venv` e instale as dependências
conforme [Instalação do ambiente](#guia-de-primeira-execução-por-sistema-operacional).

### 1. Organizar os dados de treinamento (opcional)

O organizador recebe uma pasta com arquivos de texto e cria os ZIPs das
rodadas. `--source` e `--target` são obrigatórios; não há caminhos padrão no
código. Para criar todas as rodadas, a origem precisa conter pelo menos
175 arquivos; eles são selecionados recursivamente, ordenados e copiados
para lotes `dt1` (25), `dt2` (50) e `dt3` (100).
O destino deve ser `assets/data_training` para que a pipeline o encontre
automaticamente.

```bash
./run/organizar_pasta_de_treinamento.sh \
  --source /caminho/para/THUCNews1 \
  --target assets/data_training
```

Também é possível usar `python -m src.app_ia organize` com os mesmos argumentos
ou executar diretamente `python src/app_organizer/organizar_pasta_de_treinamento.py`
com `--source` e `--target`.
O organizador apaga no destino os arquivos ZIP e as pastas cujos nomes começam
com `dt` antes de recriá-los; não use como destino uma pasta com dados `dt*`
que deseja preservar. Se você já tem os arquivos `dt1.zip`, `dt2.zip`, etc.,
pode pular esta etapa e colocá-los diretamente em `assets/data_training/`.

### 2. Executar a pipeline completa com LoRA

O comando abaixo treina as rodadas ZIP `dt1`, `dt2` e `dt3` em sequência,
continua o adaptador LoRA de uma rodada para a seguinte e publica snapshots,
releases e o modelo `FINAL`. Se existirem arquivos `.parquet` em
`assets/parquet/`, eles também serão processados depois das rodadas ZIP.
Substitua o nome do modelo por um modelo Hugging Face ao qual sua conta tenha
acesso:

```bash
./run/training_pipeline.sh \
  --train-model \
  --base-model meta-llama/Meta-Llama-3-8B \
  --finetuning-method lora \
  --epochs 1
```

LoRA é o método padrão e pode ser executado sem GPU, embora treinar um modelo
grande em CPU seja muito lento e exija bastante memória. A execução começando
em `dt1` limpa `outputs/training_model/`; faça backup dos resultados anteriores
se precisar mantê-los.

Para também mesclar e registrar cada snapshot treinado no Ollama, além de criar
tags separadas para cada release e `FINAL`, inicie o servidor Ollama e acrescente
`--publish-ollama` ao comando. Essa opção exige `--train-model` e uma versão do
Ollama que aceite `ollama create --experimental`; requer espaço e memória para
exportar temporariamente os pesos completos.

### 3. Executar a pipeline completa com QLoRA

Para treinar usando quantização de 4 bits, escolha `qlora`:

```bash
./run/training_pipeline.sh \
  --train-model \
  --base-model meta-llama/Meta-Llama-3-8B \
  --finetuning-method qlora \
  --epochs 1
```

QLoRA requer Linux, GPU NVIDIA com CUDA funcional e `bitsandbytes`; não há
fallback para CPU. Para testar a instalação ou o formato dos dados antes de
um treino longo, omita `--train-model` (a pipeline só prepara os datasets e
artefatos) ou limite a execução a `--rounds dt1`.

Os scripts `run/*.sh` usam o ambiente `.venv` do projeto. Como alternativa,
ative esse ambiente e substitua `./run/training_pipeline.sh` por
`python -m src.app_ia.pipeline`, mantendo os mesmos argumentos. Os scripts
`.sh` são para Linux/macOS; no Windows, use o comando Python.

### P11/P12 revisados de 06/12/2026

Os dados incorporados ao notebook `experimento_ultimo.ipynb` foram incorporados
ao projeto em `assets/data/SWPC_06122026_DADOS_P11_P12.zip`. O módulo dedicado
extrai os arquivos, valida os hashes da planilha e dos corpora e audita:

- P11: 2.000 exemplos de treino e 200 de validação, sem overlap de caracteres.
- P12: 2.000 exemplos inversos de treino e 200 de validação, sem overlap.
- Modelo-base: `meta-llama/Meta-Llama-3-8B-Instruct`.
- P11: QLoRA, 2 épocas, comprimento máximo 512.
- P12: QLoRA, 3 épocas, comprimento máximo 384.

```bash
./run/app_p11_p12.sh P11 --audit-only
./run/app_p11_p12.sh P12 --audit-only

./run/app_p11_p12.sh P11
./run/app_p11_p12.sh P12
```

Para avaliar uma execução treinada:

```bash
make p11-evaluate
make p12-evaluate
make p11-evaluate-xgrammar
make p12-evaluate-xgrammar
```

Os pilotos P09/P10 usam o pacote Kaggle auditado fornecido separadamente:

```bash
SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p09-audit
SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p10-audit
SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p09-train
SOURCE=/caminho/XS_BNF_P09_P10_dados_auditados.zip make p10-train
```

Também é possível usar o script diretamente:

```bash
./run/app_p09_p10.sh P09 --source /caminho/pacote.zip --audit-only
./run/app_p09_p10.sh P10 --source /caminho/pacote.zip --audit-only
./run/app_p09_p10.sh P09 --source /caminho/pacote.zip
./run/app_p09_p10.sh P10 --source /caminho/pacote.zip
```

P09/P10 podem ser avaliados após o treino:

```bash
SOURCE=/caminho/pacote.zip make p09-evaluate
SOURCE=/caminho/pacote.zip make p10-evaluate
./run/app_p09_p10.sh P09 --source /caminho/pacote.zip --evaluate --adapter outputs/training/P09_06122026/adapter_final --xgrammar
./run/app_p09_p10.sh P10 --source /caminho/pacote.zip --evaluate --adapter outputs/training/P10_06122026/adapter_final --xgrammar
```

P07/P08 exigem o JSONL original e o ZIP de preparação corrigida:

```bash
SOURCE=/caminho/pasta_ou_zip make p07-audit
SOURCE=/caminho/pasta_ou_zip make p08-audit
SOURCE=/caminho/pasta_ou_zip make p07-train
SOURCE=/caminho/pasta_ou_zip make p08-train
./run/app_p07_p08.sh P07 --source /caminho/pasta_ou_zip --audit-only
./run/app_p07_p08.sh P08 --source /caminho/pasta_ou_zip --audit-only
```

P05/P06 reutilizam o arquivo auditado do Piloto 04:

```bash
SOURCE=/caminho/dataset_p05_p06 make p05-audit
SOURCE=/caminho/dataset_p05_p06 make p06-audit
SOURCE=/caminho/dataset_p05_p06 make p05-train
SOURCE=/caminho/dataset_p05_p06 make p06-train
./run/app_p05_p06.sh P05 --source /caminho/dataset_p05_p06 --audit-only
./run/app_p05_p06.sh P06 --source /caminho/dataset_p05_p06 --audit-only
```

Piloto 04:

```bash
SOURCE=/caminho/dataset_p04 make p04-audit
SOURCE=/caminho/dataset_p04 make p04-control-train
SOURCE=/caminho/dataset_p04 make p04-experimental-train
./run/app_p04.sh --source /caminho/dataset_p04 --audit-only
```

Pilotos 02/03:

```bash
SOURCE=/caminho/pilotos02_03 make piloto02-audit
SOURCE=/caminho/pilotos02_03 make piloto02-train
SOURCE=/caminho/pilotos02_03 make piloto03-baseline
SOURCE=/caminho/pilotos02_03 ADAPTER=/caminho/adaptador make piloto03-evaluate
./run/app_pilot_baseline.sh --source /caminho/pilotos02_03 --action audit
```

Carregamento P01 do modelo base:

```bash
HF_TOKEN=hf_xxx make model-load-check
./run/app_model_loader.sh --hf-token hf_xxx
```

O carregador usa o modelo `meta-llama/Meta-Llama-3-8B-Instruct` em NF4,
exige GPU CUDA e aceita `HF_TOKEN` ou `HUGGING_FACE_HUB_TOKEN`.

Auditoria da migração P01-P12:

```bash
make migration-audit
./run/app_migration_audit.sh
```

Avaliação comparativa P04-P12:

```bash
PILOT=P05 SOURCE=/caminho/dataset ADAPTER=/caminho/adapter make evaluation
./run/app_evaluation.sh P05 --source /caminho/dataset --adapter /caminho/adapter --xgrammar --package
```

As avaliações são gravadas em `outputs/experimento/P11_06122026/` e
`outputs/experimento/P12_06122026/`, com `predictions.jsonl` e `summary.json`.
As condições com XGrammar continuam disponíveis no módulo legado
`src/app_legados/app_xgrammar_swpc.py`; o módulo P11/P12 registra essa
separação em vez de simular restrições que não foram executadas.

Todas as células Python do notebook podem ser preservadas separadamente:

```bash
make export-notebook
```

Isso cria uma cópia numerada em `notebooks/experimento_ultimo_extracted/`,
sem substituir os módulos executáveis do projeto.

O adaptador treinado é salvo em `outputs/training/P11_06122026/adapter_final`
ou `outputs/training/P12_06122026/adapter_final`, com manifesto e metadados
da execução.

O protocolo DRAFT XS-BNF v0.1, com 34 itens SWPC e 42 itens SWWC, está incorporado
em `assets/data/XS_BNF_v01_76_DRAFT.jsonl`. Ele é exploratório e não substitui
o protocolo oficial T1-T5 fornecido pelo professor.

### 4. Executar o experimento

Coloque uma frase por arquivo `.txt` ou `.json` em
`outputs/experimento/frases/`. Cada entrada precisa de uma referência JSON
correspondente em `outputs/experimento/esperada/` (mesmo nome-base ou mesma
frase). A pasta `esperada/` contém as referências tokenizadas pelo banco SWPC.
Depois do treinamento, compare os modelos publicados:

```bash
./run/app_experimento.sh
# Alternativa com o ambiente virtual ativado:
python -m src.app_experimento.experimento
```

As respostas são salvas por modelo em `outputs/experimento/obtida/<MODELO>/`.
Relatórios timestampados em TSV, com métricas de tokens, componentes e subárvores
da decomposição SWPC, ficam em `outputs/experimento/comparada/`. O comparador dá
crédito parcial por caracteres/componentes reconhecidos mesmo quando a palavra
ou a árvore inteira diverge; informa também acertos, faltantes, extras, precisão,
recall, F1 e correspondência exata. Os modelos devem responder com JSON estrito
contendo tokens, caracteres, componentes e filhos recursivos; resposta inválida
é erro de formato, sem reinterpretar o texto. Adaptadores LoRA/QLoRA são carregados
via Transformers/PEFT; modelos sem adaptador usam o Ollama. Use `--legacy` para
executar o fluxo anterior baseado em caracteres e relatórios JSON. Veja
[Experimento comparativo](#experimento-comparativo) para os formatos e opções.
Durante a execução, o terminal mostra o modelo e a frase atuais, o resultado
de cada resposta e, ao final, o ranking e os caminhos dos relatórios.

---

## Pré-requisitos Gerais

- **Git** instalado no sistema.
- **Python 3.10 ou superior** (testado em 3.10, 3.11, 3.12 e 3.13). Recomenda-se usar uma versão estável instalada no PATH.
- **Ollama** (necessário para o experimento comparativo e alguns fluxos legados; não é necessário para a preparação padrão dos datasets).
- **(Opcional) Aceleração por GPU / Hardware**:
  - **Linux / Windows**: Placa de vídeo NVIDIA com suporte a CUDA para inferência rápida.
  - **macOS**: Apple Silicon (M1/M2/M3/M4) com suporte nativo a Metal/MPS.
  - **CPU**: Funciona perfeitamente em modo CPU (pode levar mais tempo por inferência dependendo da máquina).

## Empacotamento do projeto

  Para criar o arquivo [`ia.zip`](ia.zip) na raiz do projeto, sem incluir as
  pastas `assets/`, `outputs/` e `.venv/`, execute:

  ```bash
  make package
  ```

  O comando também exclui o próprio arquivo ZIP, caches `__pycache__` e arquivos
  compilados Python.

---

## Instalação e Configuração do Ollama

O experimento comparativo e o script legado
`src/app_legados/app_com_swpc.py` dependem de uma instância local do **Ollama**
rodando na porta padrão `11434`.

### 1. Instalação por Sistema Operacional

- **macOS**:
  - Baixe o instalador `.dmg` em [ollama.com/download/mac](https://ollama.com/download/mac) ou instale via Homebrew:
    ```bash
    brew install ollama
    ```
- **Linux**:
  - Execute o instalador oficial no terminal:
    ```bash
    curl -fsSL https://ollama.ai/install.sh | sh
    ```
- **Windows**:
  - Baixe o instalador oficial `OllamaSetup.exe` em [ollama.com/download/windows](https://ollama.com/download/windows) e execute a instalação.

### 2. Iniciar o Servidor Ollama

> [!IMPORTANT]
> **Você deve manter o servidor do Ollama em execução** em um terminal separado (ou deixá-lo rodando em segundo plano) antes de executar o script Python.

- **No terminal (Linux, macOS ou Windows PowerShell/CMD)**:
  Abra um terminal exclusivo e execute:

  ```bash
  ollama serve
  ```

  _(Deixe este terminal aberto enquanto utiliza os experimentos do projeto)._

  > **Nota no Windows e macOS**: Se você instalou o Ollama como aplicativo de desktop, ele pode iniciar automaticamente na barra de tarefas / bandeja do sistema. Para verificar se ele já está rodando, abra o navegador ou execute no terminal:
  >
  > ```bash
  > curl http://127.0.0.1:11434/
  > ```
  >
  > A resposta esperada é: `Ollama is running`.

### 3. Baixar o Modelo do Experimento

O baseline do experimento usa o modelo **`llama3:9b`**. Em outro terminal, faça o download do modelo:

```bash
ollama pull llama3:9b
```

Para confirmar que o modelo foi instalado com sucesso, liste os modelos locais:

```bash
ollama list
```

_(Você deverá ver `llama3:9b` listado)._

---

## Guia de Primeira Execução por Sistema Operacional

Escolha a seção correspondente ao seu sistema operacional para clonar o repositório, criar o ambiente virtual e instalar as dependências.

### 🐧 Linux

1. **Clonar o repositório e entrar na pasta**:

   ```bash
   git clone https://github.com/kassioalves/LLama_to_chinese.git
   cd LLama_to_chinese
   ```

2. **Criar o ambiente virtual (`.venv`)**:

   ```bash
   python3 -m venv .venv
   ```

3. **Ativar o ambiente virtual**:

   ```bash
   source .venv/bin/activate
   ```

4. **Atualizar o pip e instalar as dependências**:

   ```bash
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt
   ```

   _(Opcional - Suporte a GPU NVIDIA)_: Caso queira utilizar CUDA no PyTorch, instale a versão com suporte a CUDA de acordo com as instruções em [pytorch.org](https://pytorch.org/get-started/locally/).

5. **(Opcional) Dar permissão de execução aos scripts shell**:
   ```bash
   make permissoes
   # ou
   chmod +x ./run/*.sh ./run/legacy/*.sh
   ```

---

### 🍎 macOS

1. **Clonar o repositório e entrar na pasta**:

   ```bash
   git clone https://github.com/kassioalves/LLama_to_chinese.git
   cd LLama_to_chinese
   ```

2. **Criar o ambiente virtual (`.venv`)**:

   ```bash
   python3 -m venv .venv
   ```

3. **Ativar o ambiente virtual**:

   ```bash
   source .venv/bin/activate
   ```

4. **Atualizar o pip e instalar as dependências**:

   ```bash
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt
   ```

5. **(Opcional) Dar permissão aos scripts de execução**:
   ```bash
   chmod +x ./run/*.sh ./run/legacy/*.sh
   ```

---

### 🪟 Windows (PowerShell / Prompt)

1. **Clonar o repositório e entrar na pasta**:

   ```powershell
   git clone https://github.com/kassioalves/LLama_to_chinese.git
   cd LLama_to_chinese
   ```

2. **Criar o ambiente virtual (`.venv`)**:

   ```powershell
   python -m venv .venv
   ```

3. **Ativar o ambiente virtual**:
   - **No PowerShell**:
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
     > **Atenção (Erro de política de execução no PowerShell)**: Se você receber um erro informando que a execução de scripts está desabilitada (`cannot be loaded because running scripts is disabled on this system`), libere a sessão atual com:
     >
     > ```powershell
     > Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
     > .\.venv\Scripts\Activate.ps1
     > ```
   - **No Prompt de Comando (CMD)**:
     ```cmd
     .\.venv\Scripts\activate.bat
     ```

4. **Atualizar o pip e instalar as dependências**:
   ```powershell
   python -m pip install --upgrade pip setuptools wheel
   python -m pip install -r requirements.txt
   ```

---

## Pipeline de treinamento

O pipeline está implementado em `src/app_ia/pipeline/` e é iniciado com
`python -m src.app_ia.pipeline`. Ele recebe textos em lotes ZIP e, em seguida,
processa cada arquivo Parquet encontrado na pasta configurada. Para gerar os
datasets, a aplicação também precisa do banco SWPC em SQLite.

### 1. Instalar dependências

Na raiz do repositório, crie/ative o ambiente e instale os pacotes:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt
```

No Windows, ative o ambiente com `.\.venv\Scripts\Activate.ps1`.
`pyarrow` é necessário para ler Parquet. O modo de preparação dos datasets não
carrega modelos Transformers nem exige GPU. O fine-tuning real precisa também
das dependências de treinamento já listadas em `requirements.txt`, memória
suficiente e acesso ao modelo Hugging Face escolhido.

### 2. Preparar os arquivos de entrada

Os arquivos de entrada não são todos distribuídos no repositório. Coloque-os
nestes caminhos relativos à raiz:

```text
assets/
├── data/
│   └── swpc_bnf_db.sqlite
├── data_training/
│   ├── dt1.zip
│   ├── dt2.zip
│   └── dt3.zip
└── parquet/                 # opcional
    ├── corpus_01.parquet
    └── corpus_02.parquet
```

**Banco SWPC:** o arquivo padrão é
`assets/data/swpc_bnf_db.sqlite`. Ele deve ser obtido de uma fonte autorizada;
não é distribuído pelo projeto. O processamento precisa das tabelas
`hanzi`, `hanzi_swpc` e `swpc_code`. Para a análise completa de palavras e
estruturas, o banco também deve conter `swwc_words`,
`swwc_word_components` e `bnf_structures`.

**Lotes ZIP:** cada arquivo deve se chamar exatamente como uma rodada
(`dt1.zip`, `dt2.zip`, etc.) e conter arquivos de texto `.txt` codificados em
UTF-8. Os `.txt` podem estar em subpastas dentro do ZIP, mas seus nomes-base
devem ser únicos porque são extraídos para uma pasta plana. O pipeline processa,
no máximo, a quantidade da rodada: `dt1` até 25 arquivos; `dt2` até 50;
`dt3` até 100.
Se usar `--rounds` para selecionar rodadas específicas, cada ZIP selecionado
precisa existir.

**Parquet (opcional):** use arquivos `.parquet` que contenham uma coluna de
texto. O nome preferido é `text`; também são reconhecidos `content`, `body`,
`sentence`, `prompt` e `corpus`. A coluna deve conter textos, idealmente como
strings UTF-8. Para outro nome, informe `--parquet-text-column NOME`. A busca
automática em `assets/parquet/` considera apenas arquivos `.parquet` diretamente
nessa pasta, em ordem alfabética. Cada arquivo encontrado vira uma etapa
incremental depois dos ZIPs e gera um snapshot e uma release.
Para gerar arquivos de amostra com 500 registros, consulte
[CONTRIBUTORS.md](CONTRIBUTORS.md).

Um Parquet pode ser processado explicitamente com `--source-parquet`. Nesse
modo, o pipeline não faz a descoberta automática da pasta de Parquet:

```bash
python -m src.app_ia.pipeline \
  --source-parquet assets/parquet/corpus_01.parquet \
  --rounds dt1
```

Com o script auxiliar, use os mesmos argumentos:

```bash
./run/training_pipeline.sh \
  --source-parquet assets/parquet/corpus_01.parquet \
  --rounds dt1
```

Também é possível passar uma pasta como `--source-parquet`; os Parquets dentro
dela serão lidos em ordem. Mesmo nesse modo, selecione as rodadas ZIP que deseja
executar com `--rounds` (por exemplo, `--rounds dt1`).

### 3. Executar

Para validar a configuração com uma rodada:

```bash
python -m src.app_ia.pipeline --rounds dt1
# Alternativa usando o ambiente .venv do projeto
./run/training_pipeline.sh --rounds dt1
```

Para executar todas as rodadas ZIP por padrão, na sequência `dt1`, `dt2` e
`dt3`, e depois processar os Parquets de `assets/parquet/`:

```bash
python -m src.app_ia.pipeline
# Alternativa equivalente por script
./run/training_pipeline.sh
```

É possível selecionar rodadas:

```bash
python -m src.app_ia.pipeline --rounds dt1 dt2
```

Os scripts de `run/` localizam a raiz do projeto e usam o ambiente `.venv`
criado na instalação. Passe neles os mesmos argumentos que passaria ao módulo
Python. No Windows, use os comandos `python -m ...` com o ambiente virtual
ativado; os scripts `.sh` são para Linux e macOS.

O comando limpa **todo** o diretório `outputs/training_model/` ao começar
pela rodada `dt1`. Faça backup dos resultados anteriores se quiser preservá-los.
Os artefatos gerados incluem datasets `.jsonl`, resumos `.json`, snapshots,
Modelfiles, releases, o modelo `FINAL` e o catálogo
`outputs/training_model/ia_llama_models.txt`.

### 4. Fine-tuning supervisionado (opcional)

Sem `--train-model`, o pipeline gera/prepara os datasets e os artefatos de
publicação, mas não ajusta os pesos do modelo. Com `--train-model`, executa
fine-tuning causal supervisionado com LoRA ou QLoRA. Cada rodada continua
treinando o adaptador da rodada anterior; para começar uma sequência do zero,
execute a partir de `dt1` (isso limpa `outputs/training_model/`).

O dataset de cada rodada é dividido de forma determinística: por padrão, 10%
fica reservado para validação (`--eval-split-ratio`, configurável) e usa seed
42 (`--seed`). O manifesto de treinamento registra `eval_loss`,
`eval_perplexity`, a quantidade de exemplos de treino/validação e os parâmetros
do treino. Com menos de dois exemplos, a validação é omitida; um dataset vazio
é rejeitado.

```bash
python -m src.app_ia.pipeline \
  --rounds dt1 \
  --train-model \
  --base-model meta-llama/Meta-Llama-3-8B \
  --epochs 1 \
  --finetuning-method lora
```

LoRA é o método padrão e salva apenas o adaptador treinado, com rank 8,
alpha 16 e dropout 0,05. É possível configurar os hiperparâmetros e selecionar
QLoRA (quantização NF4 de 4 bits):

```bash
./run/training_pipeline.sh \
  --rounds dt1 \
  --train-model \
  --base-model meta-llama/Meta-Llama-3-8B \
  --epochs 1 \
  --finetuning-method qlora \
  --lora-rank 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --training-precision auto
```

QLoRA exige Linux, uma GPU NVIDIA CUDA funcional e `bitsandbytes`; `auto`
seleciona bf16 quando suportado pela GPU, fp16 para outras GPUs CUDA e fp32
quando executado por CPU. QLoRA não tem fallback para CPU. LoRA pode ser
executado sem CUDA, mas o treinamento de modelos grandes por CPU é muito lento
e pode exceder a memória disponível. `--lora-target-modules` permite indicar
um ou mais módulos do modelo; o padrão cobre projeções de atenção e MLP comuns
em modelos Llama.

O modelo precisa estar disponível para download no Hugging Face e, se exigir
autorização, a conta deve ter acesso aprovado e token configurado. O checkpoint
do adaptador PEFT e `training_manifest.json` são salvos dentro do snapshot da
rodada, em `checkpoint/`. O experimento reconhece esse manifesto e executa cada
adaptador com seu modelo-base via Transformers/PEFT. Os Modelfiles continuam
disponíveis para modelos Ollama sem adaptador; exportar os adaptadores para um
modelo nativo Ollama não faz parte deste fluxo. Esse modo consome recursos
significativos; comece com `dt1`.

### Arquivos gerados pelo dataset

Os datasets de análise são JSON Lines (`.jsonl`), em UTF-8, com um objeto JSON
por linha. Cada registro contém `id`, `source_file`, `source_path`, `text`,
`decoded`, `token_analysis` e `summary`. O pipeline também converte cada registro
para JSONL de fine-tuning com uma lista `messages` contendo as mensagens
`system`, `user` e `assistant`.

Os nomes dos diretórios usados sob `assets/` e `outputs/` são centralizados em
[`src/asset_directories.py`](src/asset_directories.py) e
[`src/output_directories.py`](src/output_directories.py), respectivamente.

O código do pipeline está organizado em `src/app_ia/pipeline/`: `config.py` reúne as configurações, `common.py` os utilitários, `rounds.py` processa cada rodada, `publishing.py` publica releases e `FINAL`, `runner.py` orquestra a execução e `cli.py` contém a interface de linha de comando. Execute-o com `python -m src.app_ia.pipeline`. O módulo `src/app_ia/training_pipeline.py` expõe as funções públicas de treinamento.

As funções de geração de datasets usadas pelo pipeline estão em `src/app_ia/dataset_builder.py`. A CLI independente fica em `src/app_legados/app_training_dataset.py`.

O organizador dos arquivos de treinamento fica em `src/app_organizer/` e pode
ser executado pelo script `./run/organizar_pasta_de_treinamento.sh` ou pelo
comando `python -m src.app_ia organize`. Ele precisa de uma pasta de textos de
origem e produz ZIPs por rodada; ambos os comandos exigem `--source` e
`--target`, informados pelo usuário.

Documentação detalhada: [TRAINING_MODEL.md](docs/documentacoes/TRAINING_MODEL.md).

## Experimento comparativo

Para modelos sem adaptador PEFT, inicie o Ollama e disponibilize o modelo-base
referenciado pelos Modelfiles.

Modelos que possuem adaptador LoRA/QLoRA treinado são carregados pelo experimento
com o modelo-base Hugging Face e o adaptador PEFT registrado no manifesto de
cada snapshot/release/FINAL. Esses modelos são executados via Transformers,
sem substituir o adaptador por um Modelfile genérico do Ollama. Modelos sem
adaptador treinado continuam sendo criados e executados pelo Ollama.

O fluxo padrão lê um arquivo `.txt` ou `.json` por frase em
`outputs/experimento/frases/` e sua referência JSON em
`outputs/experimento/esperada/`. A correspondência entre entrada e referência
usa o nome-base do arquivo ou o texto da frase. A comparação remove a repetição
literal da frase de entrada e mede tokens SWC e componentes SWPC: acertos,
faltantes, extras, erros, precisão, recall, F1 e correspondência exata. A taxa
de acerto é o recall micro; o F1 combinado, média do F1 de tokens e componentes,
define o ranking. Essas métricas medem cobertura estrutural em relação à
referência e não substituem a avaliação semântica humana.

```bash
ollama serve
# Em outro terminal:
ollama pull llama3:8b
```

Execute o experimento pelo módulo Python ou pelo script de conveniência:

```bash
python -m src.app_experimento.experimento
# Alternativa por script em Linux/macOS:
./run/app_experimento.sh
```

Use `--phrase-dir`, `--expected-dir`, `--obtained-dir` e `--comparison-dir` para
alterar as pastas padrão. As respostas JSON ficam em
`outputs/experimento/obtida/<MODELO>/<EXECUCAO>/`; as tabelas
`resumo_modelos.tsv` e `comparacao_frases.tsv` e o manifesto JSON são salvos em
`outputs/experimento/comparada/<EXECUCAO>/`. `latest.json` aponta para a execução
mais recente. Consulte [APP_EXPERIMENTO.md](docs/documentacoes/APP_EXPERIMENTO.md)
para formatos e métricas. O fluxo anterior continua disponível com `--legacy`.

## Scripts de execução

Os scripts em `run/` são atalhos para as aplicações principais e aceitam os
mesmos argumentos de suas CLIs:

| Script | Aplicação |
| --- | --- |
| `./run/training_pipeline.sh` | Pipeline de treinamento |
| `./run/app_experimento.sh` | Experimento comparativo |
| `./run/organizar_pasta_de_treinamento.sh` | Organizador dos lotes |
| `./run/app_tokenizer.sh` | Tokenizador SWC/SWPC |

Os scripts localizam a raiz do projeto e usam o ambiente `.venv`; portanto,
crie-o e instale as dependências antes de executar. No Windows, use os comandos
`python -m ...` com o ambiente ativado, pois os scripts `.sh` são destinados a
Linux/macOS. Experimentos e CLIs legados ficam em `run/legacy/`, por exemplo
`./run/legacy/app_com_swpc.sh` e `./run/legacy/app_xgrammar_swpc.sh`.

## Como executar os exemplos

O banco SQLite SWPC completo não é incluído no controle de versão. Obtenha-o
de uma fonte autorizada e coloque-o em `assets/data/`:

- **Banco SWPC padrão**: `assets/data/swpc_bnf_db.sqlite`. No pipeline, um banco em outro local pode ser informado com `--db-path CAMINHO`.
- **Modelo do banco**: consulte o [diagrama entidade-relacionamento em PlantUML](docs/documentacoes/banco_swpc_bnf_db.puml).
- **Onde colocar**:
  ```bash
  mkdir -p assets/data
  cp /caminho/para/swpc_bnf_db.sqlite assets/data/swpc_bnf_db.sqlite
  ```

> [!NOTE]
> **Modo Fallback Automático**: Caso você não tenha o banco SQLite, não se preocupe! O script `app_com_swpc.py` detecta automaticamente a ausência do banco e entra em modo fallback com os terminais básicos (`木`, `目`, `雨`, `日`, `口`, `水`), permitindo testar toda a lógica do projeto sem travar. A gramática SWPC completa compilada continua disponível em `assets/grammar/swpc.bnf`.

---

## Como Executar os Experimentos

Certifique-se de que o seu ambiente virtual (`.venv`) está ativado antes de executar qualquer comando.

### Experimento Principal via Ollama (`app_com_swpc.py`)

Este experimento executa 10 prompts de consulta de caracteres chineses, solicita ao modelo uma resposta em JSON com a estrutura formal SWPC e valida se a expressão gerada está em conformidade com as regras gramaticais.

1. **Certifique-se de que o Ollama está rodando**:
   - Em um terminal: `ollama serve` (ou via app Ollama).
2. **Execute o script**:
   - **Linux / macOS**:
     ```bash
    python src/app_legados/app_com_swpc.py
     # ou utilizando o script auxiliar:
     ./run/legacy/app_com_swpc.sh
     ```
   - **Windows**:
     ```powershell
     python src\app_legados\app_com_swpc.py
     ```

#### Ajustes para máquinas modestas (Timeout e Limite de Tokens)

Cada prompt tem limite padrão de 256 tokens gerados e timeout de 180 segundos. Em computadores mais lentos ou executando somente em CPU, você pode limitar o número de tokens gerados e o tempo de espera:

- **Linux / macOS**:
  ```bash
  OLLAMA_NUM_PREDICT=64 OLLAMA_TIMEOUT_SECONDS=90 python src/app_legados/app_com_swpc.py
  ```
- **Windows (PowerShell)**:
  ```powershell
  $env:OLLAMA_NUM_PREDICT="64"
  $env:OLLAMA_TIMEOUT_SECONDS="90"
  python src\app_legados\app_com_swpc.py
  ```

#### Saída e Resultados

Os resultados com a avaliação de validade de cada prompt serão salvos em:

```
outputs/swpc_results.json
```

---

### Experimento com Decodificação Restrita via XGrammar (`app_xgrammar_swpc.py`)

Este modo utiliza o modelo Hugging Face `meta-llama/Meta-Llama-3-8B` e aplica a gramática formal SWPC diretamente na distribuição de probabilidade dos tokens (Logits Processor) via XGrammar. **Não necessita do Ollama**.

- **Executar para um caractere específico (ex: `水` - água)**:
  - **Linux / macOS**:
    ```bash
    python src/app_legados/app_xgrammar_swpc.py --hanzi 水
    # ou via script:
    ./run/legacy/app_xgrammar_swpc.sh
    ```
  - **Windows**:
    ```powershell
    python src\app_legados\app_xgrammar_swpc.py --hanzi 水
    ```

- **Parâmetros disponíveis**:
  - `--hanzi <char>`: Caractere chinês alvo cuja regra gramatical será selecionada.
  - `--model <nome>`: Modelo Hugging Face compatível (padrão: `meta-llama/Meta-Llama-3-8B`).
  - `--grammar <caminho>`: Arquivo de gramática EBNF (padrão: `assets/grammar/swpc.bnf`).
  - `--max-new-tokens <n>`: Quantidade máxima de novos tokens gerados (padrão: 128).

---

### Scripts Auxiliares

- **`src/app_legados/app_sem.py`**: Geração simples usando Hugging Face sem nenhuma restrição gramatical (linha de base).
  ```bash
  python src/app_legados/app_sem.py
  ```
- **`src/app_legados/app_com.py`**: Demonstração legada de uso do XGrammar.
  ```bash
  python src/app_legados/app_com.py
  ```

Observação: alguns scripts carregam modelos grandes e precisam de acesso à internet (Hugging Face) e recursos de memória. Para executar apenas partes que não exigem modelo, revise o código e comente o carregamento do modelo.

## Erros comuns e como resolver

- ModuleNotFoundError: No module named 'transformers'
  - Certifique-se de ativar o venv e instalar dependências: `source .venv/bin/activate` + `pip install -r requirements.txt`.

- Erros relacionados a XGrammar / Unicode ao compilar a gramática
  - Verifique a codificação dos arquivos de gramática (UTF-8) e a integridade dos arquivos em `assets/grammar`. O código inclui uma sanitização de gramática para tentar filtrar linhas inválidas, mas regras malformadas podem precisar de limpeza manual.

- Problemas de memória ou GPU
  - Use um modelo menor, rode no modo CPU (sem device_map) ou execute em uma máquina com mais memória/GPU.

## Créditos e autoria

Consulte os autores em [AUTHORS](AUTHORS) e as contribuições em [CONTRIBUTORS.md](CONTRIBUTORS.md).

## Recomendação para reprodução

1. Criar e ativar o venv
2. Instalar dependências
3. Colocar os arquivos SQLite em `assets/data/` (se necessários)
4. Rodar o script legado desejado com `python src/app_legados/app_com_swpc.py`

````

---

## Testes Automatizados

O projeto conta com suítes de testes unitários abrangendo os módulos de pipeline, tokenização, dataset, experimento e gramática SWPC.

### 1. Execução Básica dos Testes

- **Linux / macOS**:
  ```bash
  make test             # Via unittest
  make test-pytest      # Via pytest
  # ou diretamente:
  python -m pytest
  python -m unittest discover -s tests -v
  ```

- **Windows**:
  ```powershell
  python -m pytest
  # ou
  python -m unittest discover -s tests -v
  ```

---

## Cobertura de Código (Coverage.py)

O projeto está integrado ao **Coverage.py** para aferição de cobertura de código da pasta `src/` e geração de relatórios tanto em modo texto no terminal quanto em HTML interativo.
O relatório considera desvios condicionais e exige cobertura mínima global de 95%; `coverage report` falha se a meta não for atingida.

### 1. Via Script Shell (Linux / macOS)

O script unificado executa os testes com coleta, emite o relatório no terminal e gera o relatório HTML:

```bash
./run/test_coverage.sh
```

### 2. Via Makefile

```bash
# Relatório no terminal:
make test-cov

# Relatório navegável em HTML (gerado em htmlcov/):
make test-cov-html

# Limpeza dos arquivos de relatório e cache do coverage:
make clean-cov
```

### 3. Via Linha de Comando (CLI com ambiente `.venv` ativo)

```bash
# 1. Executar testes coletando cobertura
coverage run -m pytest

# 2. Exibir o relatório de cobertura no terminal
coverage report

# 3. Gerar o relatório interativo em HTML
coverage html
```

### 4. Visualização do Relatório HTML

O relatório HTML é salvo na pasta `htmlcov/` e pode ser visualizado no navegador:

- **Ponto de entrada:** `htmlcov/index.html`
- **Abrir no navegador:**
  - macOS: `open htmlcov/index.html`
  - Linux: `xdg-open htmlcov/index.html`
  - Windows: `Start-Process htmlcov/index.html`

Para mais detalhes sobre as métricas por módulo e a arquitetura de testes, consulte o [Relatório de Cobertura de Testes (Issue #13)](docs/testes/relatorio_cobertura_issue_13.md).

---

## Variáveis de Ambiente Úteis

| Variável                 | Padrão                   | Descrição                                                         |
| :----------------------- | :----------------------- | :---------------------------------------------------------------- |
| `OLLAMA_BASE_URL`        | `http://127.0.0.1:11434` | URL base do servidor Ollama.                                      |
| `OLLAMA_TIMEOUT_SECONDS` | `180`                    | Tempo máximo de espera para cada resposta do modelo.              |
| `OLLAMA_NUM_PREDICT`     | `256`                    | Quantidade máxima de tokens gerados por prompt no Ollama.         |
| `SWPC_DB_FILENAME`       | _(automático)_           | Nome do arquivo SQLite em `assets/data/` (ex: `swpc_bnf.sqlite`). |
| `HF_TOKEN`               | _(opcional)_             | Token do Hugging Face para baixar modelos que exigem autorização. |

---

## Resolução de Problemas Comuns (Troubleshooting)

### 1. `ConnectionRefusedError: [Errno 61] Connection refused` ou `Ollama indisponível`

- **Causa**: O serviço do Ollama não está ativo na porta `11434`.
- **Solução**: Abra um terminal e execute `ollama serve`. Deixe o processo rodando enquanto executa os scripts do projeto. Se estiver no macOS ou Windows, você também pode abrir o aplicativo Ollama pela interface gráfica.

### 2. `RuntimeError: Modelo 'llama3:8b' não está instalado no Ollama`

- **Causa**: O modelo especificado no script ainda não foi baixado localmente.
- **Solução**: Execute `ollama pull llama3:8b` no terminal e aguarde o término do download.

### 3. Windows PowerShell: `A execução de scripts foi desabilitada neste sistema`

- **Causa**: A política de execução do PowerShell bloqueia scripts não assinados por padrão.
- **Solução**: No terminal do PowerShell antes de ativar o venv, execute:
  ```powershell
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
  .\.venv\Scripts\Activate.ps1
  ```

### 4. `ModuleNotFoundError: No module named 'transformers'` ou `'xgrammar'`

- **Causa**: O ambiente virtual não está ativo ou as dependências não foram instaladas.
- **Solução**: Certifique-se de ativar o ambiente virtual (`source .venv/bin/activate` ou `.\.venv\Scripts\Activate.ps1`) e rode:
  ```bash
  python -m pip install -r requirements.txt
  ```

### 5. Respostas muito lentas ou erro de Timeout no Ollama

- **Causa**: Máquinas que executam o modelo em CPU sem aceleração por hardware podem levar mais tempo por requisição.
- **Solução**: Diminua a quantidade de tokens ou aumente o timeout usando variáveis de ambiente:
  ```bash
  OLLAMA_NUM_PREDICT=64 OLLAMA_TIMEOUT_SECONDS=300 python src/app_legados/app_com_swpc.py
  ```

### 6. Erros de limite de download do Hugging Face (para scripts com Transformers)

- **Causa**: Limites de requisições anônimas para download de modelos no Hugging Face Hub.
- **Solução**: Obtenha um token em [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) e exporte:
  - Linux/macOS: `export HF_TOKEN="seu_token_aqui"`
  - Windows: `$env:HF_TOKEN="seu_token_aqui"`
  - Ou execute: `huggingface-cli login`

---
