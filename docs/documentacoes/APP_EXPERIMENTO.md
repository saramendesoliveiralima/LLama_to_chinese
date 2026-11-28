# Aplicação de experimento comparativo

A aplicação `src/app_experimento` executa as frases fornecidas em arquivos nos
modelos publicados pelo treinamento. Ela compara snapshots (`dt1`, `dt2`,
`dt3`), releases e `FINAL`, conforme o catálogo do treinamento.

## Objetivo

O experimento executa cada frase nos mesmos modelos e compara a saída com a
referência tokenizada correspondente. Para comparações reproduzíveis, use o
mesmo conjunto de frases e referências entre execuções.

O fluxo padrão lê os arquivos de frase e referência, executa cada modelo, decodifica
a resposta com o tokenizador SWC/SWPC e salva a resposta, sua decomposição e as
métricas por modelo e frase. Ele não treina modelos nem executa o teste PDF legado.

## Arquivos

```text
outputs/experimento/
├── frases/       # um arquivo .txt ou .json por frase
├── esperada/     # uma referência JSON por frase, tokenizada pelo SWC/SWPC
├── obtida/       # respostas por modelo e execução
└── comparada/    # relatórios TSV e manifesto da execução
```

Arquivos de frase `.txt` contêm o texto diretamente. Arquivos `.json` podem ser
uma string ou um objeto com `frase`, `phrase`, `text` ou `input`. O arquivo de
referência JSON deve conter o texto e `tokens` mais `decodificacao` (ou `decoded`),
no formato produzido pelo tokenizador. A referência é localizada pelo nome-base
ou pelo texto da frase; `index.json` é ignorado.

## Pré-requisitos

Modelos com adaptadores LoRA/QLoRA requerem as dependências Transformers/PEFT.
Modelos sem adaptador treinado são criados e executados pelo Ollama, que deve
estar instalado e ativo, e o modelo-base referenciado pelo Modelfile deve estar
disponível:

```bash
ollama pull llama3:8b
```

Também é necessário executar o treinamento antes do experimento, para que existam
o catálogo e os arquivos publicados:

```text
outputs/training_model/ia_llama_models.txt
outputs/training_model/snapshots/
outputs/training_model/releases/
outputs/training_model/final/FINAL/
```

Cada `Modelfile` deve apontar para um modelo base ou para o artefato da rodada
anterior.

## Execução padrão

```bash
python3 -m src.app_experimento.experimento
```

O pipeline de treinamento preenche o catálogo com uma linha por modelo publicado,
por exemplo:

```text
dt1_snapshot
dt2_snapshot
dt3_snapshot
RELEASE_1
FINAL
```

O experimento usa esses nomes na ordem registrada, sem procurar os modelos na
árvore de diretórios quando o catálogo existe. Se o catálogo não existir, usa a
descoberta legada de arquivos. Para cada modelo listado, executa cada arquivo de
frase e salva os resultados em uma subpasta timestampada de
`outputs/experimento/obtida/<MODELO>/`.

O terminal informa o total de frases/modelos, mostra cada modelo e cada frase
antes da inferência, exibe duração e falhas de formato/geração e imprime o
ranking ao final. As mensagens são descarregadas imediatamente para continuar
visíveis enquanto a inferência está em andamento.

## Opções

```text
--training-model-dir CAMINHO
    Diretório dos snapshots, releases, FINAL e do catálogo.
    Padrão: outputs/training_model

--phrase-dir CAMINHO
    Frases de entrada, uma por arquivo .txt ou .json.
    Padrão: outputs/experimento/frases

--expected-dir CAMINHO
    JSONs de referência tokenizados pelo SWC/SWPC.
    Padrão: outputs/experimento/esperada

--obtained-dir CAMINHO
    Respostas geradas e decodificações, organizadas por modelo.
    Padrão: outputs/experimento/obtida

--comparison-dir CAMINHO
    Relatórios TSV e manifesto JSON.
    Padrão: outputs/experimento/comparada

--timeout SEGUNDOS
    Tempo máximo de cada operação do Ollama.
    Padrão: 300

--model NOME
    Executa somente o modelo cujo nome corresponde ou contém NOME.

--legacy
    Usa o fluxo anterior, baseado em phrases.json, cobertura de caracteres,
    avaliação do prompt do professor/PDF e relatórios JSON antigos.
```

Exemplo usando caminhos alternativos e somente um modelo:

```bash
python3 -m src.app_experimento.experimento \
  --training-model-dir /dados/treinamento \
  --phrase-dir /dados/frases \
  --expected-dir /dados/esperada \
  --model FINAL
```

## Pontuação

Cada resposta precisa ser JSON estrito com tokens, caracteres, componentes
diretos e filhos recursivos. A comparação é feita na árvore SWPC da resposta,
não no texto bruto nem no arquivo:

- `corretos`: ocorrências esperadas também encontradas na resposta;
- `faltantes`: ocorrências esperadas que não apareceram;
- `extras`: ocorrências da resposta que não estão na referência;
- `erros`: faltantes + extras;
- `token_characters`: mede caracteres cobertos mesmo quando a palavra/token
  inteiro está errado;
- `components`: compara os componentes SWPC encontrados em todos os níveis;
- `tree_nodes`: compara subárvores completas; subárvores corretas recebem
  crédito mesmo se um ancestral maior divergir;
- `acurácia`/`recall`: corretos / ocorrências esperadas;
- `precisão`: corretos / ocorrências encontradas;
- `F1`: média harmônica entre precisão e recall.

O F1 combinado, usado no ranking, é a média dos F1 micro de caracteres dos
tokens, componentes e subárvores. Uma frase é exata quando a sequência de
tokens e a sequência de árvores-raiz estão corretas. Em empate, o ranking usa
taxa de frases exatas e acurácia de tokens/componentes. Os valores nas tabelas
TSV são frações entre 0 e 1. As métricas indicam correspondência parcial ou
exata com a referência estrutural, não correção semântica.

O prompt solicita uma resposta JSON com `tokens`, `characters`, `components` e
`children`. Somente JSON válido é comparado. JSON inválido é marcado como falha
de formato; a previsão fica vazia e as partes esperadas contam como faltantes.
O texto inválido não é reinterpretado.

## Resultados gerados

Cada resposta JSON é gravada em
`outputs/experimento/obtida/<MODELO>/<run_id>/<frase_id>.json` e inclui a saída
bruta, a árvore declarada, a referência e métricas de comparação.
Cada execução mantém seu próprio `run_id`; a resposta estruturada válida ou o
erro de formato também são registrados.

Os relatórios TSV ficam em `outputs/experimento/comparada/<run_id>/`:

- `resumo_modelos.tsv`: ranking, falhas de geração/formato, contagens de tokens,
  caracteres, componentes e subárvores, acurácia, precisão, recall, F1 e
  quantidade/taxa de frases exatas por modelo;
- `comparacao_frases.tsv`: uma linha por modelo e frase, com tokens e
  componentes/árvores esperados, correspondidos, faltantes e extras, além das métricas;
- `resultado.json`: manifesto com o melhor modelo, regra do ranking e caminhos
  dos relatórios.

`outputs/experimento/comparada/latest.json` aponta para o resumo mais recente.
As listas de tokens/componentes nas células TSV são JSON para manter uma
representação legível e parseável.

## Fluxo recomendado

1. Execute o treinamento para gerar o catálogo, snapshots, releases e `FINAL`.
2. Coloque cada frase e seu JSON esperado em `outputs/experimento/frases/` e
   `outputs/experimento/esperada/`.
3. Confirme que o Ollama e o modelo-base estão disponíveis para modelos sem
   adaptador PEFT.
4. Execute `./run/app_experimento.sh`.
5. Consulte `outputs/experimento/comparada/latest.json` e os TSVs da execução
   apontada para conferir o ranking e os detalhes.
6. Abra `outputs/experimento/obtida/<MODELO>/` para consultar as respostas.

## Limitações

- Modelos sem adaptador PEFT dependem do comando `ollama`, do servidor e do
  modelo-base apontado pelo Modelfile.
- Cada resposta pode variar se o modelo usar parâmetros de amostragem diferentes.
- A correspondência estrutural depende da cobertura do banco de dados do
  tokenizador e não substitui a avaliação semântica humana.
- Se o catálogo existir mas estiver vazio, ou algum nome listado não tiver
  `Modelfile` correspondente, a execução termina com erro.
- Na ausência do catálogo, modelos legados são localizados pela estrutura de
  diretórios.
