# Aplicação de simulação comparativa

A aplicação `src/app_simulation` executa um conjunto fixo de frases nos modelos
publicados pelo treinamento. Ela permite comparar a evolução entre os snapshots
intermediários (`dt1`, `dt2`, `dt3`), as releases e
`FINAL`.
Snapshots de rodadas antigas ou criados por fontes incrementais, como Parquet,
não são incluídos na comparação.

## Objetivo

A simulação usa exatamente as mesmas frases para todos os modelos. Isso reduz a
variação da comparação e permite observar se o modelo melhora à medida que novas
rodadas de treinamento são incorporadas.

A aplicação não treina modelos. Ela apenas:

1. lê `outputs/training_model/ia_llama_models.txt` para obter os nomes publicados;
2. resolve cada nome para o respectivo `Modelfile`;
3. registra cada modelo no Ollama com uma tag identificada pela execução;
4. executa as frases em cada modelo;
5. calcula uma pontuação simples para cada resposta;
6. salva as respostas e o resumo comparativo.

Após avaliar as frases de cada modelo, a aplicação envia o texto extraído de
`assets/test/Chinese_test_22082026_v03.pdf` ao mesmo modelo e salva a análise em
`outputs/final_test/<execução>/`. A extração depende do executável `pdftotext`
(Poppler) no `PATH`. Figuras do PDF não são interpretadas; quando uma questão
depender de uma figura ausente no texto extraído, o prompt orienta o modelo a
explicitar essa limitação.

## Arquivos

```text
src/app_simulation/
├── __init__.py
├── phrases.json
└── simulation.py
```

O arquivo `phrases.json` contém exatamente 100 frases chinesas relacionadas a
sociedade, produção, ciência, educação, trabalho, desenvolvimento e cooperação.
As frases são carregadas na ordem do arquivo e as primeiras `N` são usadas quando
`--count N` é informado.

## Pré-requisitos

É necessário ter o Ollama instalado e o modelo base Llama 3 disponível:

```bash
ollama pull llama3:8b
```

Também é necessário executar o treinamento antes da simulação, para que existam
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
python3 -m src.app_simulation.simulation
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

O simulador usa esses nomes na ordem registrada, sem procurar os modelos na
árvore de diretórios. Se o catálogo existir mas estiver vazio, modelos antigos
não são incluídos. Para compatibilidade, se o catálogo não existir, a aplicação
usa a descoberta de arquivos legada. Para cada modelo listado, ela executa as
100 frases e cria um resultado separado.

## Opções

```text
--training-model-dir CAMINHO
    Diretório dos snapshots, releases, FINAL e do catálogo.
    Padrão: outputs/training_model

--output-dir CAMINHO
    Diretório dos resultados.
    Padrão: outputs/simulations

--phrases CAMINHO
    Arquivo JSON com as frases.
    Padrão: src/app_simulation/phrases.json

--count N
    Quantidade de frases executadas.
    Padrão: 100

--timeout SEGUNDOS
    Tempo máximo de cada operação do Ollama.
    Padrão: 300

--final-test-pdf CAMINHO
    PDF usado no teste final após as frases.
    Padrão: assets/test/Chinese_test_22082026_v03.pdf

--final-test-output-dir CAMINHO
    Diretório das respostas do teste final.
    Padrão: outputs/final_test

--threshold VALOR
    Pontuação mínima para classificar uma resposta como acima do limiar.
    Intervalo: 0 a 1. Padrão: 0.5
```

Exemplo com 20 frases e limiar de 70%:

```bash
python3 -m src.app_simulation.simulation \
  --count 20 \
  --threshold 0.7
```

Exemplo usando outro diretório de treinamento:

```bash
python3 -m src.app_simulation.simulation \
  --training-model-dir /dados/treinamento \
  --output-dir /dados/simulacoes
```

As respostas do teste final são gravadas em Markdown e JSON, uma por modelo,
junto com um manifesto da execução:

```text
outputs/final_test/<run_id>/
├── dt1_snapshot.md
├── dt1_snapshot.json
├── RELEASE_1.md
├── RELEASE_1.json
├── FINAL.md
├── FINAL.json
└── manifest.json
```

## Pontuação

A pontuação é uma medida simples de cobertura dos caracteres chineses da frase
na resposta gerada. Primeiro, a aplicação extrai os caracteres chineses únicos
da frase. Em seguida, conta quantos desses caracteres aparecem na resposta.

Se `C` for o conjunto de caracteres da frase e `R` o conjunto de caracteres
chineses encontrados na resposta, a pontuação é:

$$
score = \frac{|C \cap R|}{|C|}
$$

Por exemplo, se a frase contém cinco caracteres distintos e a resposta contém
quatro deles:

$$
score = \frac{4}{5} = 0.8 = 80\%
$$

Uma resposta é classificada como `above_threshold` quando sua pontuação é maior
ou igual ao limiar configurado. Com o limiar padrão de `0.5`:

```text
score >= 0.5  -> acima
score <  0.5  -> abaixo
```

Essa métrica é um indicador operacional de cobertura, não uma avaliação completa
de qualidade linguística ou de correção da estrutura SWPC. Ela não mede, por
exemplo, gramática, coerência, ordem dos componentes ou fidelidade semântica.

## Resultados gerados

Cada execução salva um JSON consolidado com todas as respostas e métricas
coletadas, usando o horário local no nome do arquivo:

```text
outputs/simulations/2026_10_19_08_30_45.json
```

Os arquivos por modelo e o resumo detalhado da execução também são mantidos em
uma subpasta identificada pelo horário UTC:

```text
outputs/simulations/20261009T120000Z/
├── dt1_snapshot.json
├── dt2_snapshot.json
├── dt3_snapshot.json
├── RELEASE_1.json
├── RELEASE_2.json
├── FINAL.json
├── manifest.json
└── summary.txt
```

Além disso, a aplicação atualiza:

```text
outputs/simulations/latest.json
outputs/simulations/comparison_summary.txt
```

A pasta com timestamp preserva o histórico de cada execução. Os arquivos
`latest.json` e `comparison_summary.txt` representam somente a execução mais
recente.

## Conteúdo dos arquivos

Cada arquivo de modelo contém:

- nome e tipo do modelo;
- caminho do `Modelfile` usado;
- tag criada no Ollama para esta execução (permanece instalada);
- as frases executadas;
- respostas geradas;
- código de retorno do Ollama;
- erros capturados;
- horários de início e término;
- pontuação individual;
- caracteres reconhecidos.

O `manifest.json` contém o resumo da execução:

```json
{
  "phrase_count": 100,
  "model_count": 9,
  "best_model": "RELEASE_1",
  "models": [
    {
      "name": "RELEASE_1",
      "analyzed_files": 100,
      "above_threshold": 73,
      "below_threshold": 27,
      "average_score": 0.814,
      "threshold": 0.5
    }
  ]
}
```

## Tabela comparativa

Ao terminar, a aplicação imprime e salva uma tabela semelhante a esta:

```text
Resumo da simulacao
modelo | analisados | acima | abaixo | media

dt1_snapshot | 100 | 42 | 58 | 61.30%
dt2_snapshot | 100 | 55 | 45 | 68.20%
RELEASE_1 | 100 | 73 | 27 | 81.40%

Melhor modelo: RELEASE_1
Limiar: 50.00%
```

O melhor modelo é escolhido pela maior `average_score`. Em caso de empate, o
primeiro modelo encontrado na ordenação da execução é mantido.

## Fluxo recomendado

1. Execute o treinamento para gerar o catálogo, snapshots, releases e `FINAL`.
2. Confirme que `llama3:8b` está disponível no Ollama.
3. Execute a simulação padrão.
4. Consulte `outputs/simulations/<data_hora>.json` para todas as respostas e métricas em um arquivo.
5. Consulte `outputs/simulations/<timestamp>/` para os relatórios detalhados separados.
6. Consulte `outputs/simulations/comparison_summary.txt` para a tabela mais recente.
7. Consulte `outputs/final_test/latest.json` para localizar as respostas da análise do PDF.
8. Compare execuções diferentes usando as pastas com timestamp.

## Limitações

- A simulação depende do comando `ollama` e de um servidor Ollama funcional.
- A extração de texto do documento de teste depende do comando `pdftotext` (Poppler).
- Cada resposta pode variar se o modelo usar parâmetros de amostragem diferentes.
- A pontuação por caracteres não substitui uma avaliação humana ou uma métrica
  específica de SWPC.
- Se o catálogo existir mas estiver vazio, ou algum nome listado não tiver
  `Modelfile` correspondente, a execução termina com erro.
- Na ausência do catálogo, modelos legados são localizados pela estrutura de
  diretórios.
