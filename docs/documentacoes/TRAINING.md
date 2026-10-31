# Treinamento

Foi adicionada a pasta `assets/data_training` com uma massa de dados em língua chinesa, composta por arquivos de texto `.txt` codificados em UTF-8. Esses dados são processados pelo pipeline de treinamento Llama 3 e publicados em snapshots até a release final.

Esses arquivos foram obtidos a partir do conjunto de dados THUCNews (Chinese News Text Classification Dataset), disponível em:
https://figshare.com/articles/dataset/THUCNews_Chinese_News_Text_Classification_Dataset/28279964?file=51924092

A origem dos dados corresponde a conteúdo de portais de jornais e notícias da China, coletado para fins de classificação de textos.

Observação importante: não foram adicionados todos os arquivos do dataset original. O organizador seleciona os arquivos recursivamente, em ordem determinística, e os distribui em lotes não sobrepostos.

O conjunto é organizado em lotes ZIP (`dt1` com 50 arquivos, `dt2` com 100,
`dt3` com 200, `dt4` com 400 e `dt5` com 800) e processado pelo pipeline Llama 3 documentado em
`TRAINING_MODEL.md`.

## Arquivos de configuração

As configurações de treinamento ficam em
`src/app_ia/training/engine.py` e são representadas por duas dataclasses:

### `FineTuningConfig`

Controla a configuração geral do fine-tuning:

| Campo | Padrão | Função |
| --- | ---: | --- |
| `base_model` | `meta-llama/Meta-Llama-3-8B` | Modelo Hugging Face carregado para treinar |
| `epochs` | `1.0` | Número de passagens completas pelo dataset |
| `max_length` | `1024` | Número máximo de tokens por exemplo |
| `logging_steps` | `10` | Frequência dos registros de progresso |
| `save_strategy` | `epoch` | Momento em que checkpoints são salvos |
| `fp16` | `false` | Usa cálculos de 16 bits em GPUs compatíveis |
| `bf16` | `false` | Usa bfloat16 em hardware compatível |
| `weights` | `TrainingWeights()` | Parâmetros numéricos do otimizador |

O argumento `--base-model` da aplicação altera `base_model`, e `--epochs`
altera `epochs`:

```bash
python3 -m src.app_ia.pipeline \
	--rounds dt1 \
	--train-model \
	--base-model meta-llama/Meta-Llama-3-8B \
	--epochs 1
```

O modelo Hugging Face pode exigir autenticação e memória significativa. O nome
`llama3:8b` é o identificador correspondente no Ollama, usado nos
`Modelfile`s dos snapshots e da release.

### `TrainingWeights`

Controla os valores usados pelo `TrainingArguments` do Transformers:

| Campo | Padrão | Restrição |
| --- | ---: | --- |
| `learning_rate` | `0.00002` | Deve ser maior que zero |
| `batch_size` | `1` | Deve ser maior que zero |
| `gradient_accumulation_steps` | `8` | Deve ser maior que zero |
| `warmup_ratio` | `0.03` | Deve estar entre `0` e `1` |

Esses valores são validados ao criar a configuração. Isso evita iniciar uma
rodada com taxa de aprendizado, batch ou acumulação inválidos.

## Fórmulas matemáticas

### Batch efetivo

O modelo processa `batch_size` exemplos por passo do dispositivo e acumula os
gradientes por `gradient_accumulation_steps` passos antes de atualizar os
pesos. O batch efetivo é:

$$
B_{efetivo} = B_{dispositivo} \times G
$$

Com os valores padrão:

$$
B_{efetivo} = 1 \times 8 = 8
$$

Isso equivale, aproximadamente, a atualizar os pesos como se oito exemplos
tivessem sido processados juntos, embora o consumo de memória por passo seja
de apenas um exemplo.

### Warmup

Para uma rodada com `T` passos totais e razão de warmup `r`, o número de passos
de aquecimento é arredondado para cima:

$$
W = \lceil \max(0, T) \times r \rceil
$$

Com `T = 1000` e `r = 0.03`:

$$
W = \lceil 1000 \times 0.03 \rceil = 30
$$

Durante o warmup, a taxa começa em zero e cresce linearmente até a taxa base
`\eta`:

$$
\eta_s = \eta \times \max\left(0, \frac{s}{W}\right), \quad s < W
$$

### Decaimento linear

Depois do warmup, a taxa de aprendizado decresce linearmente até zero. Para um
passo `s`, considerando `T` passos totais:

$$
\eta_s = \eta \times \min\left(1,
\frac{\max(0, T-s)}{\max(1, T-W)}\right)
$$

Onde:

- `\eta` é `learning_rate`, por padrão `2 \times 10^{-5}`;
- `s` é o passo atual;
- `T` é o total de passos;
- `W` é o total de passos de warmup.

O código mantém a taxa em zero quando `T <= 0`, impede valores negativos no
final da rodada e usa denominador mínimo `1` para evitar divisão por zero.

### Relação com a perda

O fine-tuning usa modelagem causal de linguagem. Para uma sequência de tokens
`x_1, ..., x_n`, a perda média de entropia cruzada é:

$$
\mathcal{L}(\theta) = -\frac{1}{n}
\sum_{t=1}^{n} \log p_\theta(x_t \mid x_{<t})
$$

O otimizador ajusta os parâmetros `\theta` para reduzir essa perda. O código
usa `DataCollatorForLanguageModeling` com `mlm=False`, portanto cada token é
predito a partir dos tokens anteriores, como esperado em um modelo causal.
