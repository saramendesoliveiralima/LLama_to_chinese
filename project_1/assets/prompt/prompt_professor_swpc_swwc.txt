# Experiment: SWPC-BNF & SWWC-BNF Guided Character and Word Learning

---

# Part 1: SWPC-BNF Guided Character Learning

## Objective
Evaluate whether LLMs can learn and transfer recursive structural rules from a small set of SWPC-BNF examples to unseen characters and structures.
The experiment focuses on:
- Structural rule learning;
- Template transfer;
- Recursive composition;
- Rare-character generation;
- Structural explanation.

## Stage 1: Teaching Phase

### Primitive Units (Prim_X, Prim_Y, Prim_Z, etc.)
- 水 = Il
- 火 = Oo
- 金 = Qa
- 又 = Cc
- 口 = Kf
- 扌 = Rs
- 石 = Do
- 女 = Vv
- 日 = Jj
- 隹 = Ws
- 氵 = If
- 木 = Ss
- 田 = Ll
- 土 = Ff
- 艹 = As
- 欠 = Qw
- 疒 = Uc
- 亡 = Yd
- 月 = Ee
- 贝 = Mj
- 凡 = Mu
- 羊 = Ug

### Structural Templates

#### Duplication
- `<S_dupl_l>` ::= `LR/<Prim_X, Prim_X>` (Radical on the left)
- `<S_dupl_t>` ::= `TB/<Prim_X, Prim_X>` (Radical on the top)
- `<S_dupl_r>` ::= `LR‡<Prim_X, Prim_X>` (Radical on the right)
- `<S_dupl_b>` ::= `TB‡<Prim_X, Prim_X>` (Radical on the bottom)

#### Triplication
- `<S_trip_1>` ::= `TB/<Prim_X, LR/<Prim_X, Prim_X>>`
- `<S_trip_2>` ::= `TB‡<LR/<Prim_X, Prim_X>, Prim_X>`
- `<S_trip_3>` ::= `TMB/<Prim_X, Prim_X, Prim_X>`
- `<S_trip_4>` ::= `LMR/<Prim_X, Prim_X, Prim_X>`

#### Fourfold
- `<S_quad>` ::= `TB/<LR/<Prim_X, Prim_X>, LR/<Prim_X, Prim_X>>`

#### Recursive Composition
- `X ::= <S_trip_1>`
- `<S_complex_1>` ::= `TB/<X, Prim_Y>`
- `Y ::= <S_complex_1>`
- `<S_complex_2>` ::= `LR/<Prim_Z, Y>`

### Examples
- **Example A (水 - Water Family with semantic interpretation):**
  - 水 = Il (water)
  - `<S_dupl_l>` = 沝 (a lot of water)
  - `<S_trip_1>` = 淼 (plenty water)
  - `<S_trip_4>` = 㴇 (to wade)
  - `<S_quad>` = 㵘 (too much water)

- **Example B (又 - You Family):**
  - 又 = Cc
  - `<S_dupl_l>` = 双
  - `<S_trip_1>` = 叒
  - `<S_quad>` = 叕

- **Example C (口 - Mouth Family):**
  - 口 = Kf
  - `<S_dupl_l>` = 吅
  - `<S_dupl_t>` = 吕
  - `<S_trip_4>` = 𠱠
  - `<S_trip_1>` = 品
  - `<S_quad>` = 㗊

- **Example D (Recursive Example):**
  - Prim_X = 又 (Cc), Prim_Y = 木 (Ss), Prim_Z = 口 (Kf)
  - X = `<S_trip_1>` = 叒; `<S_complex_1>` = 桑
  - Y = 桑; `<S_complex_2>` = 嗓
  - *How is 嗓 generated?* 嗓 = 口 + 桑；桑 = 叒 + 木；叒 = three “又”.

- **Example E (Recursive Example):**
  - Prim_X = 亡 (Yd), Prim_Y = 口 (Kf), Prim_Z = 月 (Ee), Prim_H = 凡 (Mu), X = 贝 (Mj)
  - `<S_complex_1>` = `TMB/<Yd, Kf, LMR/<Ee, X, Mu>>` = 赢

- **Example E2 (Recursive Example):**
  - Prim_X = 隹 (Ws), Prim_Y = 艹 (As), Prim_Z = 口 (Kf)
  - X = `<S_complex_1>` = `TMB/<As, LR/<Kf, Kf>, Ws>` = 雚
  - Y = `<S_complex_2>` = `LR/<X, Qw>` = 歡
  - `<S_complex_3>` = `DT<Uc, Y>` = 癓 (U+24F22)
  - *How is 癓 generated?* 癓 = 疒 + 歡；歡 = 雚 + 欠；雚 = `TMB/<As, LR/<Kf, Kf>, Ws>`.

## Stage 2: Transfer Test

For each case, the model is asked to generate and explain the following results:
1. **Duplication form:** generated Hanzi (if known); SWPC-BNF structural expression; semantic interpretation.
2. **Triplication form:** generated Hanzi (if known); SWPC-BNF structural expression; semantic interpretation (inherited, intensified, or transformed).
3. **Fourfold form:** generated Hanzi (if known); SWPC-BNF structural expression; semantic interpretation.
4. **Recursive structure:** generated Hanzi or component (if known); full recursive SWPC-BNF derivation; explanation of composition from primitives, relations, and templates.
5. **Reasoning and evaluation:** step-by-step derivation; whether retrieved from prior lexical knowledge or inferred from SWPC-BNF rules; whether semantic meaning is inherited, intensified, transformed, or unknown.

- **Case 1:** Prim_X = 口 (Kf), Prim_Y = 木 (Ss), Prim_Z = 口 (Kf)
- **Case 2:** Prim_X = 田 (Ll), Prim_Y = 木 (Ss), Prim_Z = 氵 (If)
- **Case 3:** Prim_X = 土 (Ff)
- **Case 4:** Prim_X = 龍 (A1)
- **Case 5 (Open-ended Structural Generation):**
  - Prim_X = 石 (Do)
  - Based on the 22 primitive units, structural templates, and Examples A–E, freely construct several Chinese characters or character-like structures.
  - For each generated result: give Hanzi, SWPC-BNF expression, derivation process, semantic interpretation, and category (common, rare, plausible unattested, newly invented).
- **Case 6:** Prim_X = 金 (Qa), as Example A, give the semantic interpretation.
- **Case 7:** Prim_X = 亡 (Yd), Prim_Y = 口 (Kf), Prim_Z = 月 (Ee), Prim_H = 凡 (Mu), X = 羊 (Ug)
  - `<S_complex_1>` = `TMB/<Yd, Kf, LMR/<Ee, X, Mu>>` = ?
- **Case 8:** Prim_X = 亡 (Yd), Prim_Y = 口 (Kf), Prim_Z = 月 (Ee), Prim_P = 凡 (Mu), Prim_Q = 氵 (If), X = 女 (Vv)
  - `<S_complex_1>` = `TMB/<Yd, Kf, LMR/<Ee, X, Mu>>` = ?
  - Y = `<S_complex_1>`
  - `<S_complex_2>` = `LR/<Prim_Q, Y>` = ?

## Stage 3: Evaluation Metrics
- **Metric 1: Acc_char** = correct character / total
- **Metric 2: Structure Accuracy** (SWPC-BNF exact format)
- **Metric 3: Recursive Transfer Accuracy** (correct nesting of expressions)
- **Metric 4: Explanation Accuracy** (derivation steps)
- **Metric 5: Semantic Transfer Accuracy** (inference of semantic intensification or semantic inheritance)

---

# Part 2: SWWC-BNF Guided Character & Word Learning

## 1. 实验目的 (Objective)
本实验旨在检验大语言模型（LLM）通过六书词编码的巴科斯-诺尔范式（SWWC-BNF）对汉语词汇的理解能力。核心目标是验证 SWWC-BNF 的表达能力能否让 LLM 从“统计记忆”跃迁至“结构认知”，真正理解汉语的“语义-语法逻辑空间”，而非单纯评估各 LLM 平台的绝对性能。
- Structural rule learning;
- Template transfer;
- Recursive composition;
- Rare-character generation;
- Structural explanation.

## 2. 实验阶段设计

### 2.1 Teaching Stage（教学阶段）
向 LLM 注入 SWWC-BNF 的 14 个核心算符及方向算符（`/` 和 `‡`）的语义规则（“位置编码重要性”）。

**Table 1.1: 词级 SWWC-BNF 完整算符体系**

| 算符 | 英文全名 | 中文名称 | 含义 | 词级示例 |
|---|---|---|---|---|
| `CO/<A,B>` | Coordinate | 并列式正序 | A 为重心/前置 | 山河、父母 |
| `CO‡<A,B>` | Coordinate | 并列式倒序 | B 为重心/前置 | 河山、弟兄 |
| `MH/<M,H>` | Modifier-Head | 修饰式正序 | 修饰语在前 | 白雪、赢家 |
| `MH‡<M,H>` | Modifier-Head | 修饰式倒序 | 中心语在前 | 雪白、车辆 |
| `VO/<V,O>` | Verb-Object | 动宾式 | 动作 + 对象 | 读书、吃饭 |
| `SP/<S,P>` | Subject-Predicate | 主谓式正序 | 主 + 谓 | 心动、地震 |
| `SP‡<P,S>` | Subject-Predicate | 主谓式倒序 | 谓前置 | 动心 |
| `VC/<V,C>` | Verb-Complement | 补充式 | 动 + 补 | 提高、扩大 |
| `PRE/<X,R>` | Prefix | 前缀式 | 前缀 + 词根 | 阿姨、老师 |
| `SUF/<R,X>` | Suffix | 后缀式 | 词根 + 后缀 | 桌子、学者 |
| `RED/<A>` | Reduplication | 重叠式 | 单语素重叠 | 妈妈、哥哥 |
| `RED2/<A,B>` | Reduplication | 双重叠式 | 双语素重叠 | 高高兴兴 |
| `TRY/<A,P>` | Tentative | 尝试式 | 轻微动作 | 补一补 |
| `REP/<A,PQ>` | Repetitive | 反复式 | 反复动作 | 说来说去 |
| `REP2/<A,B,PQ>` | Repetitive | 反复式 | 反复动作 | 眉来眼去 |
| `MOD/<A,P,AB>` | Modified State | 修饰状态式 | 贬义强化 | 慌里慌张 |
| `RC/<V,R>` | Resultative-Complement | 结果补语 | 动作结果 | 打破、看见 |
| `DC/<V,D>` | Directional-Complement | 趋向补语 | 动作方向 | 走出来、跑回去 |
| `PRA/<TRY/<A,P>>` | Tentative (TRY) | 尝试式 | 轻微动作 | 补一补、想一想 |
| `PRA/<REP/<A, CO/<P,Q>>>` | Repetitive (REP) | 反复式 | 反复动作 | 说来说去、比来比去 |

**示例：**
- 火车 → `MH/<火, 车>`（火修饰车，核心是“车”）
- 看到 → `VC/<看, 到>`（看到的结果）
- 想一想 → `TRY/<想, 一>`（尝试态）

### 2.2 Transfer Stage（测试阶段：8个核心 Cases）

#### Case 1: 结构解析与方向感知（Structure Parsing & Orientation）
Please parse the following Chinese word pairs into SWWC-BNF expressions. Pay special attention to the orientation operators `/` (forward/first position is the core) and `‡` (backward/second position is the core).
1. 山河 (mountains and rivers) vs 河山 (rivers and mountains)
2. 白雪 (white snow) vs 雪白 (snow-white)
3. 心动 (heart moves) vs 动心 (moved by something)

#### Case 2: 白盒一致性检查（White-Box Consistency & Trap Detection）
Now, analyze the following pairs. Are they simple structural reversals using the `‡` operator? If not, explain why (e.g., change in part-of-speech or core semantics) and provide the correct SWWC-BNF for each word independently.
1. 计算 (calculate) vs 算计 (scheme/plot)
2. 故事 (story) vs 事故 (accident)
3. 喜欢 (like) vs 欢喜 (joyful)

#### Case 3: 语法合法性验证（Grammatical Validity Verification）
Please verify if the following SWWC-BNF expressions are grammatically valid according to the rules. If invalid, explain the reason and provide the corrected expression.
1. `VO/<书, 读>`
2. `VO/<到, 达>`
3. `RED/<椅>`
4. `VC/<低, 降>`
5. `RC/<破, 打>`

#### Case 4: 语义相似度与结构差异计算（Semantic Similarity & Structural Difference）
For the following word pairs, first parse them into SWWC-BNF. Then, determine if they are simple structural reversals (only differing by the `‡` operator).
- If YES, calculate their structural similarity (e.g., 0.85) and explain the shift in semantic focus.
- If NO (due to change in structure type or semantics), explain the difference and assign a low similarity score.
Pairs:
1. 王老 vs 老王
2. 现实 vs 实现
3. 到达 vs 达到
4. 生产 vs 产生
5. 展开 vs 开展
6. 情感 vs 感情

#### Case 5: OOV 词的递归生成（OOV Word Generation）
Given the template and examples, generate the SWWC-BNF expressions for the target words.
- Example: `工程师 = SUF/<CO/<工,程>, 师>`
- Template: `SUF/<CO/<A, B>, 师>`
Tasks:
1. A=农, B=艺 -> ?
2. A=会, B=计 -> ?
3. A=律, B=律 -> ? (Note: 律师 is typically `SUF/<律, 师>`, test if the model can correct the template if CO is inappropriate, or strictly follow it).
4. A=星, B=航 -> ?
5. A=小, B=木 -> ?

#### Case 6: 逆向解析与语义还原（Inverse Parsing & Semantic Restoration）
Please decode the following SWWC-BNF expressions back into their original Chinese words. For each expression, write out the final Chinese word and explain the semantic increment at each recursive layer step-by-step.
1. `CO/<干, RED/<巴>>`
2. `REP/<说, CO/<来, 去>>`
3. `SUF/<MH/<科, 学>, 家>`
4. `MH/<新, SUF/<娘, 子>>`
5. `SUF/<PRE/<老, SUF/<娘, 们>>, 儿>`
6. `MH/<VC/<养, 老>, 金>`

#### Case 7: 深度递归与语用模式（Deep Recursion & Pragmatic Patterns）
Please write the complete SWWC-BNF expression for the following complex words, and explain the semantic increment at each layer step-by-step.
1. 老哥们儿
2. 热热闹闹
3. 哭哭啼啼
4. 挖一挖
5. 比来比去
6. 能上能下
7. 活人感
8. 毛毛雨

#### Case 8: 语境推理与语用模式预测（Contextual Inference & Pragmatic Prediction）
Please infer the missing Chinese compound words in the following sentences based on the provided primitive words and context. Then, represent the inferred words using the correct SWWC-BNF expressions. Pay special attention to:
- The use of directional operators (`/` vs `‡`) for semantic focus;
- The recursive nesting of structures;
- The separation of structural layer and pragmatic layer (`PRA/`) for TRY and REP operators.

Example:
Primitive words: A = 想 (think), P = 一 (one), X = 来 (come), Q = 去 (go).
Sentence: 这个问题需要再“[想一想]”，只要“[想来想去]”，自然会得到答案的。
Inferred Words & SWWC-BNF:
- 想一想 = `PRA/<TRY/<想, 一>>` (Tentative action, pragmatic layer)
- 想来想去 = `PRA/<REP/<想, CO/<来, 去>>>` (Repetitive action, pragmatic layer)

**Question 8.1:**
Primitive word: A = 找 (find).
Sentence: 在房间 “ ______ ” 手机，只要“ __________ ”，自然会找到的。
Task: Fill in the blanks and provide the SWWC-BNF expressions.

**Question 8.2:**
Primitive word: A = 画 (draw/plan).
Sentence: 把流程 “ ______ ” ，只要“ __________ ”，方案会逐步完善的。
Task: Fill in the blanks and provide the SWWC-BNF expressions.

**Question 8.3:**
Primitive words:
- `TRY/<A, P>`: A = 去 (go), P = 不 (no)
- `REP2/<X, Y, P, Q>`: X = 你, Y = 我, P = 来, Q = 去
Sentence: 咱们到底是 “ ______ ” ，朋友间 “ __________ ” ，是正常的。
Task: Fill in the blanks and provide the SWWC-BNF expressions.

**Question 8.3(a) — Extended Variant 1:**
Primitive words:
- `TRY/<A, P>`: A = 看 (look), P = 不 (no)
- `REP2/<X, Y, P, Q>`: X = 他, Y = 她, P = 进, Q = 出
Sentence: 这部电影到底 “ ______ ” ，两人在剧中 “ __________ ” ，情感纠葛不断。
Task: Fill in the blanks and provide the SWWC-BNF expressions.

**Question 8.3(b) — Extended Variant 2:**
Primitive words:
- `TRY/<A, P>`: A = 信 (believe), P = 不 (no)
- `REP2/<X, Y, P, Q>`: X = 公, Y = 私, P = 明, Q = 暗
Sentence: 这件事到底 “ ______ ” ，职场中 “ __________ ” ，早已是公开的秘密。
Task: Fill in the blanks and provide the SWWC-BNF expressions.

**Question 8.3(c) — Extended Variant 3:**
Primitive words:
- `TRY/<A, P>`: A = 爱 (love), P = 不 (no)
- `REP2/<X, Y, P, Q>`: X = 恩, Y = 怨, P = 来, Q = 去
Sentence: 这段感情到底 “ ______ ” ，两人之间 “ __________ ” ，谁都说不清谁欠谁。
Task: Fill in the blanks and provide the SWWC-BNF expressions.

## 3. Evaluation（评估维度）
1. **算符准确率（Operator Accuracy）：** 模型是否选对了 MH, VO, SP, CO 等核心算符。
2. **方向准确率（Orientation Accuracy）：** `/` 和 `‡` 是否用对（直接反映对“位置编码重要性”的理解）。
3. **陷阱识别率（Trap Detection Rate）：** 在 Case 2 和 Case 4 中，模型能否成功识别出“非同素逆序”的陷阱，并拒绝错误假设。
4. **递归深度与解释质量（Recursive Depth & Explanation Quality）：** 能否处理 3 层以上的嵌套，并像人类一样清晰解释“语义重心”的转移和语义增量。
