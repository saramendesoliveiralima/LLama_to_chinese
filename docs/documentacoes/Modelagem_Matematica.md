# Modelagem Matemática: Decomposição Estrutural de Caracteres Chineses (SWPC) e Decodificação Restrita via LLM

Este documento estabelece a fundamentação teórica e matemática para o projeto **LLama_to_chinese**, integrando a formalização gramatical das regras estruturais do chinês (**SWPC — Spatial/Structural Writing of Chinese Characters**), a decodificação restrita por gramática via processamento de logits (**XGrammar**) e a quantificação estatística do corpus de treinamento para *fine-tuning*.

---

## 1. Formalização da Gramática Espacial SWPC (Gramática Livre de Contexto)

A decomposição dos caracteres chineses em componentes gráficos ordenados no espaço bidimensional é modelada como uma **Gramática Livre de Contexto (CFG)**, definida formalmente pela 4-tupla:

$$G_{\text{SWPC}} = (V_N, V_T, P, S)$$

Onde:

### 1.1 Conjunto de Símbolos Terminais ($V_T$)
Representa o alfabeto atômico de radicais e unidades morfológicas indivisíveis (extraídos do banco SQLite `assets/data/swpc_bnf.sqlite`):

$$V_T = \{ t_1, t_2, \dots, t_m \} \subset \Sigma_{\text{CJK}}$$

No repositório atual, $|V_T| = 685$ elementos (ex.: `水`, `木`, `目`, `雨`, `日`, `口`, `人`, `⺮`, etc.).

### 1.2 Conjunto de Símbolos Não-Terminais ($V_N$)
Representa as estruturas sintáticas abstratas e os operadores de arranjo espacial 2D:

$$V_N = \{ S, \text{LR}, \text{TB}, \text{TMB}, \text{SURROUND}, \dots \} \cup \{ \text{HANZI}_k \mid k \in \mathbb{N} \}$$

Os operadores espaciais atuam como funções de composição morfológica:
* **Composição Horizontal (Left-to-Right):**
  $$\text{LR}: (V_N \cup V_T) \times (V_N \cup V_T) \to V_N$$
  $$\text{Exemplo: } \text{LR}(木, 木) \Rightarrow 林$$

* **Composição Vertical (Top-to-Bottom):**
  $$\text{TB}: (V_N \cup V_T) \times (V_N \cup V_T) \to V_N$$
  $$\text{Exemplo: } \text{TB}(木, 木) \Rightarrow 奻 / \text{TB}(雨, 日) \Rightarrow \dots$$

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

### 2.3 Garantia de Correção Sintática
Como consequência direta do mascaramento nos estados terminais:

$$\mathbb{P}_{P_G}\left(y \in L(G_{\text{SWPC}})\right) = 1.0 \quad (100\%)$$

A decodificação guiada elimina completamente alucinações de formato, parênteses desbalanceados e caracteres não permitidos.

---

## 3. Quantificação Estatística do Corpus de Notícias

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
A taxa de cobertura SWPC para um documento $d_i$ (considerando apenas caracteres sem espaço $C_i^{\text{ns}}$) é calculada por:

$$\text{MR}(d_i) = \frac{\sum_{c \in C_i^{\text{ns}}} \mathbb{I}_{\text{SWPC}}(c)}{|C_i^{\text{ns}}|}$$

### 3.4 Estatísticas Agregadas do Corpus
Para o corpus completo de $N$ documentos ($N = 851$ arquivos no estado atual):

* **Volume Total de Caracteres Úteis:**
  $$T_{\text{chars}} = \sum_{i=1}^{N} |C_i^{\text{ns}}|$$

* **Volume Total de Tokens SWPC Cobertos:**
  $$T_{\text{mapped}} = \sum_{i=1}^{N} \sum_{c \in C_i^{\text{ns}}} \mathbb{I}_{\text{SWPC}}(c)$$

* **Taxa de Cobertura Global do Corpus:**
  $$\overline{\text{MR}}(\mathcal{D}) = \frac{T_{\text{mapped}}}{T_{\text{chars}}}$$

---

## 4. Formulação de Otimização para Fine-Tuning Supervisionado (SFT)

O objetivo do *fine-tuning* (gerado em formato de mensagens conversacionais pelo `convert_jsonl_to_finetuning_dataset`) é ajustar os parâmetros $\theta$ do modelo de linguagem $\pi_\theta$ para predizer a decomposição estrutural exata condicionada ao texto em linguagem natural:

$$\mathcal{L}_{\text{SFT}}(\theta) = - \sum_{(x, y) \in \mathcal{D}_{\text{FT}}} \sum_{t=1}^{|y|} \log \pi_\theta(y_t \mid x, y_{<t})$$

onde:
* $x$: Prompt do usuário contendo o texto em chinês a ser analisado;
* $y$: Saída estruturada contendo contagens, tipos de token e a decomposição de componentes SWPC formatada em JSON canônico.

---

## 5. Métricas de Avaliação Experimental do Modelo

Para comparar os experimentos **Sem Restrição**, **Com Ollama** e **Com XGrammar**:

### 5.1 Taxa de Conformidade Gramatical (Grammar Compliance Rate - GCR)
Mede a proporção de predições que atendem à gramática livre de contexto sem erros de parse:

$$\text{GCR} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \mathbb{I}\left(\hat{y}_q \in L(G_{\text{SWPC}})\right)$$

| Configuração | GCR Esperado |
| :--- | :---: |
| Geração Livre (Sem XGrammar) | $\approx 20\% - 40\%$ |
| Prompt Engineering (Ollama / LLaMA 3.1) | $\approx 70\% - 90\%$ |
| **Decodificação Restrita (XGrammar)** | **$100.0\%$** |

### 5.2 Acurácia Estrutural Exata (Exact Match - EM)
Mede se a estrutura SWPC predita coincide estritamente com a estrutura de referência do ideograma no banco de dados ($y_q^*$):

$$\text{EM} = \frac{1}{|Q|} \sum_{q=1}^{|Q|} \mathbb{I}(\hat{y}_q = y_q^*)$$
