# LLama_to_chinese — Configuração e Execução Local

<<<<<<< HEAD
Este repositório contém código e experimentos para integrar Modelos de Linguagem (LLMs como LLaMA e TinyLlama) com **regras estruturais de caracteres chineses (SWPC - Spatial/Structural Writing of Chinese Characters)**. O objetivo é permitir que modelos de linguagem analisem, decomponham e gerem a estrutura composicional de caracteres chineses respeitando regras gramaticais formais (EBNF/BNF).

O projeto suporta dois fluxos principais de execução:

1. **Fluxo Ollama com Validação Formal (`src/app_ia/app_com_swpc.py`)**: O modelo roda localmente via API REST do Ollama (padrão: `llama3.1:8b`), gerando JSON estruturado que é validado contra a gramática EBNF.
2. **Fluxo Hugging Face + XGrammar (`src/app_ia/app_xgrammar_swpc.py` e `app_com.py`)**: Decodificação restrita por gramática em tempo de geração (_constrained decoding_ via processador de logits do [XGrammar](https://arxiv.org/abs/2411.15100v3)) utilizando modelos locais via PyTorch/Transformers (padrão: `TinyLlama-1.1B`).
=======
Este repositório contém código e experimentos para integrar o modelo Llama 3 com **regras estruturais de caracteres chineses (SWPC - Spatial/Structural Writing of Chinese Characters)**. O objetivo é permitir que modelos de linguagem analisem, decomponham e gerem a estrutura composicional de caracteres chineses respeitando regras gramaticais formais (EBNF/BNF).

O projeto suporta dois fluxos principais de execução:

1. **Fluxo Ollama com Validação Formal (`src/app_legados/app_com_swpc.py`)**: Experimento legado que roda via API REST do Ollama.
2. **Fluxo Hugging Face + XGrammar (`src/app_legados/app_xgrammar_swpc.py`)**: Experimento legado de decodificação restrita por gramática.
>>>>>>> release/0.7.0

---

## Sumário

- [LLama\_to\_chinese — Configuração e Execução Local](#llama_to_chinese--configuração-e-execução-local)
  - [Sumário](#sumário)
  - [Pré-requisitos Gerais](#pré-requisitos-gerais)
  - [Instalação e Configuração do Ollama (Obrigatório para `app_com_swpc.py`)](#instalação-e-configuração-do-ollama-obrigatório-para-app_com_swpcpy)
    - [1. Instalação por Sistema Operacional](#1-instalação-por-sistema-operacional)
    - [2. Iniciar o Servidor Ollama](#2-iniciar-o-servidor-ollama)
    - [3. Baixar o Modelo do Experimento](#3-baixar-o-modelo-do-experimento)
  - [Guia de Primeira Execução por Sistema Operacional](#guia-de-primeira-execução-por-sistema-operacional)
    - [🐧 Linux](#-linux)
    - [🍎 macOS](#-macos)
    - [🪟 Windows (PowerShell / Prompt)](#-windows-powershell--prompt)
  - [Dados (SQLite) e Gramática](#dados-sqlite-e-gramática)
- [copiar ou mover os .sqlite para assets/data/](#copiar-ou-mover-os-sqlite-para-assetsdata)
  - [Pipeline de treinamento](#pipeline-de-treinamento)
  - [Como executar os exemplos](#como-executar-os-exemplos)
  - [Como Executar os Experimentos](#como-executar-os-experimentos)
    - [Experimento Principal via Ollama (`app_com_swpc.py`)](#experimento-principal-via-ollama-app_com_swpcpy)
      - [Ajustes para máquinas modestas (Timeout e Limite de Tokens)](#ajustes-para-máquinas-modestas-timeout-e-limite-de-tokens)
      - [Saída e Resultados](#saída-e-resultados)
    - [Experimento com Decodificação Restrita via XGrammar (`app_xgrammar_swpc.py`)](#experimento-com-decodificação-restrita-via-xgrammar-app_xgrammar_swpcpy)
    - [Scripts Auxiliares](#scripts-auxiliares)
  - [Erros comuns e como resolver](#erros-comuns-e-como-resolver)
  - [Créditos e autoria](#créditos-e-autoria)
  - [Recomendação para reprodução](#recomendação-para-reprodução)
  - [Variáveis de Ambiente Úteis](#variáveis-de-ambiente-úteis)
  - [Resolução de Problemas Comuns (Troubleshooting)](#resolução-de-problemas-comuns-troubleshooting)
<<<<<<< HEAD
    - [1. `ConnectionRefusedError: [Errno 61] Connection refused` ou `Ollama indisponível`](#1-connectionrefusederror-errno-61-connection-refused-ou-ollama-indisponível)
    - [2. `RuntimeError: Modelo 'llama3.1:8b' não está instalado no Ollama`](#2-runtimeerror-modelo-llama318b-não-está-instalado-no-ollama)
=======

  ## Treinamento real

  O pipeline separa preparação de dados e treinamento de pesos. Por padrão, ele
  gera os datasets e snapshots sem baixar modelos nem consumir GPU. Para executar
  fine-tuning causal com Transformers em uma rodada pequena:

  ```bash
  python -m src.app_ia.app_model_training \
    --source-dir assets/data_training \
    --db-path assets/data/swpc_bnf_db.sqlite \
    --training-model-dir training_model \
    --rounds dt1 \
    --train-model \
    --base-model meta-llama/Meta-Llama-3-8B \
    --epochs 1
  ```

  O checkpoint Hugging Face e `training_manifest.json` ficam dentro do snapshot.
  As classes `FineTuningConfig` e `FineTuningEngine`, em
  `src/app_ia/training/engine.py`, mantem a configuracao e a execucao separadas
  do processamento de dataset. O treinamento exige memoria suficiente para o
  modelo escolhido; comece com `dt1` antes de processar todas as rodadas.

  Cada registro tambem passa por `ChineseTokenizer`, em
  `src/app_ia/tokenizer.py`. Ele segmenta palavras chinesas usando as entradas
  SWC cadastradas, usa cada caractere como fallback e decodifica seus componentes
  SWPC. O resultado fica no campo `decoded` do JSONL e tambem na resposta
  supervisionada usada no fine-tuning.

  ## Simulação comparativa

  Depois de publicar os modelos, execute as mesmas 100 frases em cada snapshot e
  na release final usando:

  ```bash
  python -m src.app_simulation.simulation
  ```

  Os resultados são salvos em `outputs/simulation/<timestamp>/`, com um JSON
  para cada modelo e um `manifest.json` para comparação. O arquivo de frases
  padrão fica em `src/app_simulation/phrases.json`. É possível informar outro
  diretório de modelos ou limitar a quantidade com `--training-model-dir` e
  `--count`.

  A documentação detalhada está em [APP_SIMULATION.md](APP_SIMULATION.md).
    - [1. `ConnectionRefusedError: [Errno 61] Connection refused` ou `Ollama indisponível`](#1-connectionrefusederror-errno-61-connection-refused-ou-ollama-indisponível)
    - [2. `RuntimeError: Modelo 'llama3:8b' não está instalado no Ollama`](#2-runtimeerror-modelo-llama38b-não-está-instalado-no-ollama)
>>>>>>> release/0.7.0
    - [3. Windows PowerShell: `A execução de scripts foi desabilitada neste sistema`](#3-windows-powershell-a-execução-de-scripts-foi-desabilitada-neste-sistema)
    - [4. `ModuleNotFoundError: No module named 'transformers'` ou `'xgrammar'`](#4-modulenotfounderror-no-module-named-transformers-ou-xgrammar)
    - [5. Respostas muito lentas ou erro de Timeout no Ollama](#5-respostas-muito-lentas-ou-erro-de-timeout-no-ollama)
    - [6. Erros de limite de download do Hugging Face (para scripts com Transformers)](#6-erros-de-limite-de-download-do-hugging-face-para-scripts-com-transformers)

---

## Pré-requisitos Gerais

- **Git** instalado no sistema.
- **Python 3.10 ou superior** (testado em 3.10, 3.11, 3.12 e 3.13). Recomenda-se usar uma versão estável instalada no PATH.
<<<<<<< HEAD
- **Ollama** (necessário para rodar o script `src/app_ia/app_com_swpc.py`).
=======
- **Ollama** (necessário apenas para os experimentos em `src/app_legados/`).
>>>>>>> release/0.7.0
- **(Opcional) Aceleração por GPU / Hardware**:
  - **Linux / Windows**: Placa de vídeo NVIDIA com suporte a CUDA para inferência rápida.
  - **macOS**: Apple Silicon (M1/M2/M3/M4) com suporte nativo a Metal/MPS.
  - **CPU**: Funciona perfeitamente em modo CPU (pode levar mais tempo por inferência dependendo da máquina).

---

## Instalação e Configuração do Ollama (Obrigatório para `app_com_swpc.py`)

<<<<<<< HEAD
O script `src/app_ia/app_com_swpc.py` depende de uma instância local do **Ollama** rodando na porta padrão `11434`. Se o Ollama não for iniciado previamente ou o modelo não estiver instalado, você receberá um erro de conexão (`Connection refused`).
=======
O script legado `src/app_legados/app_com_swpc.py` depende de uma instância local do **Ollama** rodando na porta padrão `11434`.
>>>>>>> release/0.7.0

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

<<<<<<< HEAD
O script utiliza por padrão o modelo **`llama3.1:8b`**. Em outro terminal, faça o download do modelo:

```bash
ollama pull llama3.1:8b
=======
O script utiliza por padrão o modelo **`llama3:8b`**. Em outro terminal, faça o download do modelo:

```bash
ollama pull llama3:8b
>>>>>>> release/0.7.0
```

Para confirmar que o modelo foi instalado com sucesso, liste os modelos locais:

```bash
ollama list
```

<<<<<<< HEAD
_(Você deverá ver `llama3.1:8b` listado)._
=======
_(Você deverá ver `llama3:8b` listado)._
>>>>>>> release/0.7.0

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
   chmod +x ./run/*.sh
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
   chmod +x ./run/*.sh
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

## Dados (SQLite) e Gramática

Por proteção de direitos autorais e distribuição, os arquivos SQLite usados pelo projeto NÃO são incluídos no repositório. Se o fluxo do projeto requer arquivos em `assets/data/*.sqlite`, obtenha-os junto às fontes autorizadas ou ao responsável pelo projeto e coloque-os localmente em `assets/data/`.

Para facilitar a reprodução, crie a pasta caso ela não exista e coloque os arquivos necessários:

mkdir -p assets/data

# copiar ou mover os .sqlite para assets/data/

## Pipeline de treinamento

O projeto também inclui um pipeline de treinamento em etapas para processar lotes de arquivos em ZIP, gerar datasets por rodada, publicar snapshots intermediários e produzir um artefato final de release para uso em Ollama. O fluxo cobre as etapas de limpeza do workspace, extração de arquivos TXT, geração de métricas e exportação dos artefatos finais.

Documentação detalhada: [TRAINING_MODEL.md](TRAINING_MODEL.md)

## Como executar os exemplos

Com o venv ativado, execute os scripts diretamente com Python. Exemplos:
Por proteção de direitos autorais e distribuição de fontes de pesquisa, o banco SQLite SWPC completo não é incluído no controle de versão do repositório.

- **Arquivos aceitos**: `assets/data/swpc_bnf.sqlite` ou `assets/data/swpc_bnf_db.sqlite` (ambos são detectados automaticamente, ou você pode definir o nome com `export SWPC_DB_FILENAME=seu_banco.sqlite`).
- **Onde colocar**:
  ```bash
  mkdir -p assets/data
  cp /caminho/para/swpc_bnf.sqlite assets/data/swpc_bnf.sqlite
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
<<<<<<< HEAD
     python src/app_ia/app_com_swpc.py
=======
    python src/app_legados/app_com_swpc.py
>>>>>>> release/0.7.0
     # ou utilizando o script auxiliar:
     ./run/app_com_swpc.sh
     ```
   - **Windows**:
     ```powershell
     python src\app_ia\app_com_swpc.py
     ```

#### Ajustes para máquinas modestas (Timeout e Limite de Tokens)

Cada prompt tem limite padrão de 256 tokens gerados e timeout de 180 segundos. Em computadores mais lentos ou executando somente em CPU, você pode limitar o número de tokens gerados e o tempo de espera:

- **Linux / macOS**:
  ```bash
<<<<<<< HEAD
  OLLAMA_NUM_PREDICT=64 OLLAMA_TIMEOUT_SECONDS=90 python src/app_ia/app_com_swpc.py
=======
  OLLAMA_NUM_PREDICT=64 OLLAMA_TIMEOUT_SECONDS=90 python src/app_legados/app_com_swpc.py
>>>>>>> release/0.7.0
  ```
- **Windows (PowerShell)**:
  ```powershell
  $env:OLLAMA_NUM_PREDICT="64"
  $env:OLLAMA_TIMEOUT_SECONDS="90"
  python src\app_ia\app_com_swpc.py
  ```

#### Saída e Resultados

Os resultados com a avaliação de validade de cada prompt serão salvos em:

```
outputs/swpc_results.json
```

---

### Experimento com Decodificação Restrita via XGrammar (`app_xgrammar_swpc.py`)

<<<<<<< HEAD
Este modo utiliza modelos Hugging Face (por padrão `TinyLlama/TinyLlama-1.1B-Chat-v1.0`) e aplica a gramática formal SWPC diretamente na distribuição de probabilidade dos tokens (Logits Processor) via XGrammar. **Não necessita do Ollama**.
=======
Este modo utiliza o modelo Hugging Face `meta-llama/Meta-Llama-3-8B` e aplica a gramática formal SWPC diretamente na distribuição de probabilidade dos tokens (Logits Processor) via XGrammar. **Não necessita do Ollama**.
>>>>>>> release/0.7.0

- **Executar para um caractere específico (ex: `水` - água)**:
  - **Linux / macOS**:
    ```bash
<<<<<<< HEAD
    python src/app_ia/app_xgrammar_swpc.py --hanzi 水
=======
    python src/app_legados/app_xgrammar_swpc.py --hanzi 水
>>>>>>> release/0.7.0
    # ou via script:
    ./run/app_xgrammar_swpc.sh
    ```
  - **Windows**:
    ```powershell
    python src\app_ia\app_xgrammar_swpc.py --hanzi 水
    ```

- **Parâmetros disponíveis**:
  - `--hanzi <char>`: Caractere chinês alvo cuja regra gramatical será selecionada.
<<<<<<< HEAD
  - `--model <nome>`: Modelo Hugging Face compatível (padrão: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`).
=======
  - `--model <nome>`: Modelo Hugging Face compatível (padrão: `meta-llama/Meta-Llama-3-8B`).
>>>>>>> release/0.7.0
  - `--grammar <caminho>`: Arquivo de gramática EBNF (padrão: `assets/grammar/swpc.bnf`).
  - `--max-new-tokens <n>`: Quantidade máxima de novos tokens gerados (padrão: 128).

---

### Scripts Auxiliares

- **`src/app_ia/app_sem.py`**: Geração simples usando Hugging Face sem nenhuma restrição gramatical (linha de base).
  ```bash
  python src/app_ia/app_sem.py
  ```
<<<<<<< HEAD
- **`src/app_ia/app_com.py`**: Demonstração de uso do XGrammar com uma gramática EBNF simples de exemplo (`assets/grammar/grammar.ebnf`).
  ```bash
  python src/app_ia/app_com.py
=======
- **`src/app_legados/app_com.py`**: Demonstração legada de uso do XGrammar.
  ```bash
  python src/app_legados/app_com.py
>>>>>>> release/0.7.0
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

Consulte os autores e contribuições do projeto em [AUTHORS.md](AUTHORS.md).

## Recomendação para reprodução

1. Criar e ativar o venv
2. Instalar dependências
3. Colocar os arquivos SQLite em `assets/data/` (se necessários)
4. Rodar o script legado desejado com `python src/app_legados/app_com_swpc.py`

````

---

## Testes Automatizados

Para validar as regras da gramática SWPC, a integridade do compilador e a sanitização de regras:

- **Linux / macOS**:
```bash
make test
# ou diretamente:
python -m unittest discover -s tests -v
````

- **Windows**:
  ```powershell
  python -m unittest discover -s tests -v
  ```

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

````

---

## Testes Automatizados

Para validar as regras da gramática SWPC, a integridade do compilador e a sanitização de regras:

- **Linux / macOS**:
```bash
make test
# ou diretamente:
python -m unittest discover -s tests -v
````

- **Windows**:
  ```powershell
  python -m unittest discover -s tests -v
  ```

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

### 2. `RuntimeError: Modelo 'llama3.1:8b' não está instalado no Ollama`

- **Causa**: O modelo especificado no script ainda não foi baixado localmente.
- **Solução**: Execute `ollama pull llama3.1:8b` no terminal e aguarde o término do download.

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
  OLLAMA_NUM_PREDICT=64 OLLAMA_TIMEOUT_SECONDS=300 python src/app_ia/app_com_swpc.py
  ```

### 6. Erros de limite de download do Hugging Face (para scripts com Transformers)

- **Causa**: Limites de requisições anônimas para download de modelos no Hugging Face Hub.
- **Solução**: Obtenha um token em [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) e exporte:
  - Linux/macOS: `export HF_TOKEN="seu_token_aqui"`
  - Windows: `$env:HF_TOKEN="seu_token_aqui"`
  - Ou execute: `huggingface-cli login`

---
