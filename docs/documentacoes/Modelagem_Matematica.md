# Modelagem Matemática: Decomposição Estrutural de Caracteres Chineses (SWPC) e Decodificação Restrita via LLM

Este documento estabelece a fundamentação teórica e matemática para o projeto **LLama_to_chinese**, integrando a formalização gramatical das regras estruturais do chinês (**SWPC — Spatial/Structural Writing of Chinese Characters**), a decodificação restrita por gramática via processamento de logits (**XGrammar**) e a quantificação estatística do corpus de treinamento para *fine-tuning*.

---

## 1. Formalização da Gramática Espacial SWPC (Gramática Livre de Contexto)

A decomposição dos caracteres chineses em componentes gráficos ordenados no espaço bidimensional é modelada como uma **Gramática Livre de Contexto (CFG)**, definida formalmente pela 4-tupla:

$$G_{\text{SWPC}} = (V_N, V_T, P, S)$$

Onde:

### 1.1 Conjunto de Símbolos Terminais ($V_T$)
Representa o alfabeto atômico de radicais e unidades morfológicas indivisíveis (extraídos do banco SQLite `assets/data/swpc_bnf_db.sqlite`):

$$V_T = \{ t_1, t_2, \dots, t_m \} \subset \Sigma_{\text{CJK}}$$

O conjunto $V_T$ é carregado do banco e sua cardinalidade depende da versão desse banco. Exemplos de terminais incluem `水`, `木`, `目`, `雨`, `日`, `口`, `人` e `⺮`.

### 1.2 Conjunto de Símbolos Não-Terminais ($V_N$)
Representa as estruturas sintáticas abstratas e os operadores de arranjo espacial 2D:

$$V_N = \{ S, \text{LR}, \text{TB}, \text{TMB}, \text{SURROUND}, \dots \} \cup \{ \text{HANZI}_k \mid k \in \mathbb{N} \}$$

Os operadores espaciais atuam como funções de composição morfológica:
* **Composição Horizontal (Left-to-Right):**
  $$\text{LR}: (V_N \cup V_T) \times (V_N \cup V_T) \to V_N$$
  $$\text{Exemplo: } \text{LR}(木, 木) \Rightarrow 林$$

* **Composição Vertical (Top-to-Bottom):**
  $$\text{TB}: (V_N \cup V_T) \times (V_N \cup V_T) \to V_N$$
  A ordem dos argumentos representa os componentes superior e inferior.

* **Composição Ternária Vertical (Top-Middle-Bottom):**
  $$\text{TMB}: (V_N \cup V_T)^3 \to V_N$$

### 1.3 Regras de Produção ($P$)
Definidas na forma Backus-Naur Estendida (EBNF):

$$S \to \text{terminal} \mid \text{LR}(\alpha, \beta) \mid \text{TB}(\alpha, \beta) \mid \text{TMB}(\alpha, \beta, \gamma) \mid \dots$$
$$\alpha, \beta, \gamma \in (V_N \cup V_T)$$
$$\text{terminal} \to t_1 \mid t_2 \mid \dots \mid t_m$$
$$\text{HANZI}_k \to \text{expressão estrutural canônica de } c_k$$

### 1.4 Símbolo Inicial ($S$)
O axioma inicial da gramática corresponde à regra `root`.

A linguagem gerada por $G_{\text{SWPC}}$ é o conjunto de todas as árvores sintáticas válidas:

$$L(G_{\text{SWPC}}) = \{ w \in V_T^* \mid S \Rightarrow^* w \}$$

---

## 2. Decodificação Restrita por Gramática (*Constrained Decoding*)

### 2.1 Modelo Autorregressivo Padrão (Sem Restrição)
Em um Modelo de Linguagem Grande (LLM) autorregressivo com vocabulário $\mathcal{V}$, dado um prompt $x = (x_1, \dots, x_n)$, a distribuição de probabilidade para a geração do próximo token $y_t \in \mathcal{V}$ condicionado ao histórico de tokens $y_{<t} = (y_1, \dots, y_{t-1})$ é dada pela função softmax sobre o vetor de *logits* $z_t \in \mathbb{R}^{|\mathcal{V}|}$:

$$P(y_t = v \mid x, y_{<t}) = \frac{\exp\left(z_t(v) / \tau\right)}{\sum_{w \in \mathcal{V}} \exp\left(z_t(w) / \tau\right)}$$

onde $\tau > 0$ é o parâmetro de temperatura ($\tau = 0$ corresponde à amostragem gulosa / *argmax*).

Em amostragem livre, existe probabilidade não-nula de gerar sequências sintaticamente inválidas:

$$P(y \notin L(G_{\text{SWPC}})) > 0$$

### 2.2 Máscara de Logits Guiada pelo XGrammar
O **XGrammar** constrói um autômato determinístico a partir de $G_{\text{SWPC}}$ e do vocabulário do tokenizador $\mathcal{V}$. No instante $t$, o parser formal identifica o subconjunto de tokens que mantêm a sequência gerada como um prefixo válido de alguma palavra da linguagem:

$$\mathcal{A}(y_{<t}) = \{ v \in \mathcal{V} \mid \exists u \in \mathcal{V}^*, \, (y_{<t} \cdot v \cdot u) \in L(G_{\text{SWPC}}) \}$$

O processador de logits projeta uma máscara binária $\mathcal{M}_t \in \{0, -\infty\}^{|\mathcal{V}|}$:

$$\mathcal{M}_t(v) = \begin{cases} 
0, & \text{se } v \in \mathcal{A}(y_{<t}) \\
-\infty, & \text{se } v \notin \mathcal{A}(y_{<t})
\end{cases}$$

Os logits restritos $\tilde{z}_t$ são computados por:

$$\tilde{z}_t(v) = z_t(v) + \mathcal{M}_t(v)$$

A distribuição restrita final resulta em:

$$P_{G}(y_t = v \mid x, y_{<t}) = \begin{cases}
\dfrac{\exp\left(z_t(v) / \tau\right)}{\sum_{w \in \mathcal{A}(y_{<t})} \exp\left(z_t(w) / \tau\right)}, & \text{se } v \in \mathcal{A}(y_{<t}) \\
0, & \text{se } v \notin \mathcal{A}(y_{<t})
\end{cases}$$

### 2.3 Escopo da restrição
Se o processador de logits é aplicado em todos os passos e a geração termina
em um estado de aceitação da gramática, a saída pertence à linguagem formal
reconhecida pelo parser:

$$y \in L(G_{\text{SWPC}})$$

Essa propriedade é sintática e depende da gramática compilada e da integração
do processador de logits. Ela não garante que a decomposição seja semanticamente
correta, corresponda ao banco ou que uma execução interrompida ou truncada
produza uma expressão completa. A taxa observada de conformidade deve ser
medida em experimentos; não é inferida apenas a partir dessa propriedade.

---

## 3. Quantificação Estatística do Corpus de Treinamento

O módulo `app_training_dataset.py` processa uma coleção de documentos em texto puro $\mathcal{D} = \{ d_1, d_2, \dots, d_N \}$.

Para cada documento $d_i$, define-se a sequência de caracteres $C_i = (c_{i,1}, c_{i,2}, \dots, c_{i,L_i})$.

### 3.1 Função de Classificação de Caracteres
Seja $\text{Cat}: \Sigma \to \{ \text{chinese}, \text{digit}, \text{latin}, \text{punct}, \text{space}, \text{other} \}$:

$$\text{Cat}(c) = \begin{cases}
\text{chinese}, & \text{se } c \in [\text{U+4E00}, \text{U+9FFF}] \\
\text{digit}, & \text{se } c \in [0-9] \\
\text{latin}, & \text{se } c \in [a-zA-Z] \\
\text{punct}, & \text{se } c \in \{ \text{。}, \text{，}, \text{；}, \dots \} \\
\text{space}, & \text{se } c \in \{ \text{' '}, \text{'\textbackslash t'}, \text{'\textbackslash n'} \} \\
\text{other}, & \text{caso contrário}
\end{cases}$$

### 3.2 Função de Mapeamento SWPC
Seja $\mathcal{K}_{\text{SWPC}}: \Sigma_{\text{CJK}} \to \mathcal{P}(V_T)$ a função que mapeia um ideograma aos seus componentes ordenados cadastrados na tabela `hanzi_swpc`:

$$\mathcal{K}_{\text{SWPC}}(c) = (s_1, s_2, \dots, s_k), \quad s_j \in V_T$$

O predicado de cobertura booleana é:

$$\mathbb{I}_{\text{SWPC}}(c) = \begin{cases} 1, & \text{se } |\mathcal{K}_{\text{SWPC}}(c)| > 0 \\ 0, & \text{caso contrário} \end{cases}$$

### 3.3 Taxa de Mapeamento SWPC por Documento
Na métrica operacional do pipeline, a unidade contabilizada é cada caractere
não branco (não cada palavra do segmentador). Para o documento $d_i$, seja
$C_i^{\text{ns}}$ a sequência desses caracteres. A taxa de cobertura SWPC é:

$$\text{MR}(d_i) =
\begin{cases}
\frac{\sum_{c \in C_i^{\text{ns}}} \mathbb{I}_{\text{SWPC}}(c)}
{|C_i^{\text{ns}}|}, & |C_i^{\text{ns}}| > 0 \\
0, & |C_i^{\text{ns}}| = 0
\end{cases}$$

### 3.4 Estatísticas Agregadas do Corpus
Para um corpus de $N$ documentos, em que $N$ depende da fonte e dos filtros da
execução:

* **Volume Total de Caracteres Úteis:**
  $$T_{\text{chars}} = \sum_{i=1}^{N} |C_i^{\text{ns}}|$$

* **Volume Total de Caracteres Não Brancos Mapeados:**
  $$T_{\text{mapped}} = \sum_{i=1}^{N} \sum_{c \in C_i^{\text{ns}}} \mathbb{I}_{\text{SWPC}}(c)$$

* **Taxa de Cobertura Global do Corpus:**
  $$\overline{\text{MR}}(\mathcal{D}) =
  \begin{cases}
  \frac{T_{\text{mapped}}}{T_{\text{chars}}}, & T_{\text{chars}} > 0 \\
  0, & T_{\text{chars}} = 0
  \end{cases}$$

---

## 4. Formulação de Otimização para Fine-Tuning Supervisionado (SFT)

O `convert_jsonl_to_finetuning_dataset` transforma cada registro em mensagens
`system`, `user` e `assistant`. O prompt do usuário inclui até 3.000 caracteres
do texto e solicita contagens, tipos de token, mapeamentos SWPC e taxa de
cobertura. A resposta de referência contém um JSON serializado com o resumo,
a decodificação por palavra e caractere e a análise SWPC selecionada. Portanto,
o alvo é conteúdo derivado do dataset e do banco, não uma anotação independente
de correção semântica.

O treino serializa a conversa com o template do tokenizador do modelo quando
disponível, tokeniza com truncamento no comprimento máximo $M$ e usa o objetivo
causal de próximo token. Seja $s_i=(s_{i,1},\ldots,s_{i,T_i})$ a sequência
tokenizada da conversa $i$, limitada a $T_i \leq M$, e $\theta$ os parâmetros do
modelo. A expressão abaixo omite o fator de normalização usado para agregar a
perda durante o treinamento:

$$\mathcal{L}_{\text{CLM}}(\theta) =
-\sum_{i=1}^{N}\sum_{t=2}^{T_i}
\log \pi_\theta(s_{i,t} \mid s_{i,1},\ldots,s_{i,t-1})$$

Na implementação atual, o collator causal calcula a perda sobre a sequência
serializada inteira (exceto posições de padding), incluindo tokens das
mensagens de contexto, não exclusivamente os tokens da resposta `assistant`.
Essa distinção deve ser considerada ao interpretar o treino como SFT
condicional da resposta.

## 5. Segmentação SWC e decodificação SWPC

O tokenizador percorre cada sequência máxima de caracteres chineses do texto.
Na posição $p$, considera as palavras do vocabulário SWC que começam ali:

$$\mathcal{W}_p = \{w \in \mathcal{W} \mid x[p:p+|w|]=w\}$$

Quando $\mathcal{W}_p$ não é vazio, seleciona a palavra de maior comprimento;
caso contrário, consome o caractere atual como token de fallback. Repetindo
essa regra até o fim da sequência, obtém-se uma segmentação gulosa,
determinística segundo a ordem do vocabulário carregado. A segmentação orienta
a decodificação por palavras; a saída também inclui uma decodificação separada
de cada caractere chinês presente no texto.

Para cada caractere $c$, a decodificação consulta $\mathcal{K}_{\text{SWPC}}(c)$
e, quando disponível, a estrutura BNF associada. Os componentes são expandidos
recursivamente em uma árvore, com detecção de ciclos e limite de profundidade
16. Portanto, a árvore retornada é uma expansão limitada da estrutura
cadastrada, não uma prova de que todos os caracteres estejam mapeados ou que a
estrutura seja completa.

## 6. Avaliação comparativa da simulação

Para uma frase $q$, seja $U(q)$ o conjunto de caracteres chineses distintos
presentes na entrada e $V_m(q)$ o conjunto de caracteres chineses distintos
na resposta do modelo $m$. O simulador calcula precisão, recall e F1:

$$P(m,q)=\frac{|U(q)\cap V_m(q)|}{|V_m(q)|},\quad
R(m,q)=\frac{|U(q)\cap V_m(q)|}{|U(q)|}$$

$$\operatorname{score}(m,q)=F1(m,q)=
\begin{cases}
\dfrac{2P(m,q)R(m,q)}{P(m,q)+R(m,q)}, & P(m,q)+R(m,q)>0 \\
0, & \text{caso contrário}
\end{cases}$$

Para $Q$ frases, a média do modelo é
$\overline{s}_m = \frac{1}{Q}\sum_{q=1}^{Q}\operatorname{score}(m,q)$.
Uma frase é classificada acima do limiar $\lambda$ quando
$\operatorname{score}(m,q)\geq\lambda$. O simulador seleciona como melhor
modelo aquele com maior F1 médio. Essa medida é somente uma aproximação lexical
de precisão/recall de caracteres; não mede acurácia de decomposição SWPC,
correção gramatical ou qualidade semântica. Avaliação de validade SWPC requer
respostas de referência e validação pelo parser/gramática ou exact match contra
um conjunto de teste anotado.

Os modelos avaliados são os nomes registrados em `ia_llama_models.txt`, na
ordem de publicação: snapshots, releases incrementais e `FINAL`. Cada entrada é
associada ao seu `Modelfile`; o catálogo centralizado define quais artefatos da
execução participam da comparação.

---

## 7. Métricas de Avaliação Experimental do Modelo

Para comparar os experimentos **Sem Restrição**, **Com Ollama** e **Com XGrammar**:

### 7.1 Taxa de Conformidade Gramatical (Grammar Compliance Rate - GCR)
Mede a proporção de predições que atendem à gramática livre de contexto sem erros de parse:

$$\text{GCR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \mathbb{I}\left(\hat{y}_q \in L(G_{\text{SWPC}})\right)$$

Os valores de GCR devem ser calculados sobre um conjunto de testes e reportados
como resultados empíricos, junto ao tamanho da amostra e à versão da gramática.
Não há uma taxa percentual universal dedutível apenas a partir da configuração
de decodificação.

### 7.2 Acurácia Estrutural Exata (Exact Match - EM)
Mede se a estrutura SWPC predita coincide estritamente com a estrutura de referência do ideograma no banco de dados ($y_q^*$):

$$\text{EM} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \mathbb{I}(\hat{y}_q = y_q^*)$$

EM requer saídas de referência alinhadas às entradas avaliadas. Ela é uma
métrica experimental e não é calculada pela simulação comparativa atual, que
mede cobertura de caracteres conforme definido na Seção 6.

## 8. Abstração matemática do pipeline de publicação

Considere as rodadas selecionadas $R=(r_1,\ldots,r_K)$ e, para cada rodada,
uma fonte $D_k$ composta pelos textos não vazios lidos dos arquivos `.txt` do
ZIP ou dos registros Parquet. A preparação aplica a transformação
$F_{\text{SWPC}}$ descrita nas Seções 3 e 5 e produz um dataset $J_k$ com
resumos e decodificações por registro:

$$J_k = F_{\text{SWPC}}(D_k;\text{SQLite}_{\text{SWPC}})$$

O pipeline publica um snapshot $S_k$ com esse dataset, seu resumo, a versão em
formato de conversação, um manifesto e um `Modelfile`. Com `--train-model`, o
snapshot também contém um checkpoint produzido pelo fine-tuning causal da
Seção 4; sem essa opção, a etapa registra o estado como preparado, sem otimizar
pesos do modelo.

Depois dos snapshots das rodadas selecionadas, é criada `RELEASE_1`. Cada
Parquet processado automaticamente acrescenta um snapshot e uma release
numerada seguinte; o `Modelfile` de cada release referencia o snapshot mais
recente, e seu manifesto registra os snapshots e a release anterior. Ao fim,
`FINAL` referencia a última release. Esse encadeamento descreve a publicação
dos artefatos e suas referências de modelo-base; não implica, por si só, que o
checkpoint Hugging Face tenha sido convertido ou incorporado ao `Modelfile`.

O catálogo ordenado $C$ registra os nomes à medida que os artefatos são
publicados:

$$C = (S_1,\ldots,S_K,\text{RELEASE}_1,
S_{K+1},\text{RELEASE}_2,\ldots,\text{FINAL})$$

Os termos associados a Parquet aparecem somente quando esses arquivos são
processados; assim, o catálogo concreto contém apenas os artefatos gerados na
execução. O pipeline trunca `ia_llama_models.txt` no início. Se a primeira
rodada for `dt1`, também limpa o diretório de saída inteiro; caso contrário,
preserva artefatos anteriores, embora reinicie o catálogo. O catálogo serve à
simulação para resolver os nomes publicados em seus respectivos `Modelfile`s.

Apesar da denominação histórica “treinamento por reforço”, o fluxo descrito
implementa preparação supervisionada de dados e fine-tuning causal opcional.
Não há, nessas etapas, função de recompensa nem atualização de política por
aprendizado por reforço; a pontuação da simulação é uma avaliação posterior.
