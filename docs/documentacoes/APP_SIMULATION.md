# Aplicação de simulação comparativa

A aplicação `src/app_simulation` executa um conjunto fixo de frases nos modelos
publicados pelo treinamento. Ela permite comparar a evolução entre os snapshots
intermediários (`dt1`, `dt2`, `dt4`, `dt8`, `dt16`, `dt32`) e a release final.

## Objetivo

A simulação usa exatamente as mesmas frases para todos os modelos. Isso reduz a
variação da comparação e permite observar se o modelo melhora à medida que novas
rodadas de treinamento são incorporadas.

A aplicação não treina modelos. Ela apenas:

1. localiza os `Modelfile`s publicados pelo treinamento;
2. registra cada modelo no Ollama com uma tag temporária;
3. executa as frases em cada modelo;
4. calcula uma pontuação simples para cada resposta;
5. salva as respostas e o resumo comparativo.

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
arquivos em:

```text
outputs/training_model/snapshots/
outputs/training_model/release/
```

Cada `Modelfile` deve apontar para um modelo base ou para o artefato da rodada
anterior.

## Execução padrão

```bash
python3 -m src.app_simulation.simulation
```

A aplicação procura automaticamente:

```text
outputs/training_model/snapshots/*/Modelfile.*.snapshot
outputs/training_model/release/Modelfile.release
```

Para cada modelo encontrado, ela executa as 100 frases e cria um resultado
separado.

## Opções

```text
--training-model-dir CAMINHO
    Diretório dos snapshots e da release.
    Padrão: outputs/training_model

--output-dir CAMINHO
    Diretório dos resultados.
    Padrão: outputs/simulation

--phrases CAMINHO
    Arquivo JSON com as frases.
    Padrão: src/app_simulation/phrases.json

--count N
    Quantidade de frases executadas.
    Padrão: 100

--timeout SEGUNDOS
    Tempo máximo de cada operação do Ollama.
    Padrão: 300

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

Cada execução recebe um identificador UTC, por exemplo:

```text
outputs/simulation/20261009T120000Z/
├── dt1_snapshot.json
├── dt2_snapshot.json
├── dt4_snapshot.json
├── dt8_snapshot.json
├── dt16_snapshot.json
├── dt32_snapshot.json
├── release.json
├── manifest.json
└── summary.txt
```

Além disso, a aplicação atualiza:

```text
outputs/simulation/latest.json
outputs/simulation/comparison_summary.txt
```

A pasta com timestamp preserva o histórico de cada execução. Os arquivos
`latest.json` e `comparison_summary.txt` representam somente a execução mais
recente.

## Conteúdo dos arquivos

Cada arquivo de modelo contém:

- nome e tipo do modelo;
- caminho do `Modelfile` usado;
- tag temporária criada no Ollama;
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
  "model_count": 7,
  "best_model": "release",
  "models": [
    {
      "name": "release",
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
release | 100 | 73 | 27 | 81.40%

Melhor modelo: release
Limiar: 50.00%
```

O melhor modelo é escolhido pela maior `average_score`. Em caso de empate, o
primeiro modelo encontrado na ordenação da execução é mantido.

## Fluxo recomendado

1. Execute o treinamento e publique os snapshots e a release.
2. Confirme que `llama3:8b` está disponível no Ollama.
3. Execute a simulação padrão.
4. Consulte `outputs/simulation/<timestamp>/` para respostas detalhadas.
5. Consulte `outputs/simulation/comparison_summary.txt` para a tabela mais recente.
6. Compare execuções diferentes usando as pastas com timestamp.

## Limitações

- A simulação depende do comando `ollama` e de um servidor Ollama funcional.
- Cada resposta pode variar se o modelo usar parâmetros de amostragem diferentes.
- A pontuação por caracteres não substitui uma avaliação humana ou uma métrica
  específica de SWPC.
- Se nenhum snapshot ou release for encontrado, a execução termina com erro
  explicando o diretório pesquisado.
