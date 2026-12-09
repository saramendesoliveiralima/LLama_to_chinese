# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 33


# ===========================================================
# XS-BNF v0.1 — PREPARAÇÃO DOS TESTES
# PILOTOS 05 (SWPC) E 06 (SWWC)
#
# Não treina modelos e não altera adaptadores.
# Prepara os conjuntos para avaliação posterior.
# Gabaritos em RASCUNHO, não oficiais.
# ===========================================================

import json
import hashlib
import zipfile
from pathlib import Path
from collections import Counter

# Transcrição dos Apêndices A e B do professor.
# Campos: ID | Grupo | Item | Tarefa | Gold | Observação

FONTE = r"""A01|A1 similar shapes|呆|Parse|TB/<口,木>|radical 口
A02|A1|杏|Parse|TB/<木,口>|radical 木
A03|A1|旮|Parse|TB‡<九,日>|radical 日 (bottom)
A04|A1|旯|Parse|TB/<日,九>|radical 日 (top)
A05|A1|含|Parse|TB‡<今,口>|radical 口 (bottom)
A06|A1|吟|Parse|LR/<口,今>|radical 口
A07|A1|加|Parse|LR/<力,口>|radical 力
A08|A1|叻|Parse|LR/<口,力>|radical 口
A09|A2 repetition|犇|Parse|TB/<牛,LR/<牛,牛>>|filter vs. DB
A10|A2|猋|Parse|TB/<犬,LR/<犬,犬>>|filter vs. DB
A11|A2|骉|Parse|TB/<马,LR/<马,马>>|filter vs. DB
A12|A2|毳|Parse|TB/<毛,LR/<毛,毛>>|filter vs. DB
A13|A2|皛|Parse|TB/<白,LR/<白,白>>|filter vs. DB
A14|A2|掱|Parse|TB/<手,LR/<手,手>>|filter vs. DB
A15|A2|朤|Parse|LR/<TB/<月,月>,TB/<月,月>>|2×2 layout
A16|A2|燚|Parse|LR/<TB/<火,火>,TB/<火,火>>|2×2 layout
A17|A2|叕|Parse|TB/<LR/<又,又>,LR/<又,又>>|2×2 layout
A18|A3 recursion|璪|Parse|LR/<王,TB/<TB/<口,LR/<口,口>>,木>>|王 = 玉 radical
A19|A3|缲|Parse|LR/<纟,TB/<TB/<口,LR/<口,口>>,木>>|—
A20|A3|惙|Parse|LR/<忄,TB/<LR/<又,又>,LR/<又,又>>>|—
A21|A3|啄|Parse|LR/<口,TB/<LR/<又,又>,LR/<又,又>>>|—
A22|A3|藻|Parse|TB/<艹,LR/<氵,TB/<TB/<口,LR/<口,口>>,木>>>|depth 4
A23|A4 synthetic|X=木, TB/<X,LR/<X,X>>|Generate + name|森 = TB/<木,LR/<木,木>>|—
A24|A4|X=口, TB/<LR/<X,X>,LR/<X,X>>|Generate + name|㗊 = TB/<LR/<口,口>,LR/<口,口>>|from SWPC 02
A25|A4|X=田, TB/<X,LR/<X,X>>|Generate + name|畾 = TB/<田,LR/<田,田>>|from SWPC 02
A26|A4|X=日, TB/<X,LR/<X,X>>|Generate + name|晶 = TB/<日,LR/<日,日>>|—
A27|A4|X=土, TB/<X,LR/<X,X>>|Generate + name|垙 = TB/<土,LR/<土,土>>|—
A28|A4 abstention|X=口, TB‡<LR/<X,X>,X>|Generate + name|? = TB‡<LR/<口,口>,口>|from SWPC 02
A29|A4 abstention|X=田, LR‡<X,X>|Generate + name|? = LR‡<田,田>|from SWPC 02
A30|A5 validity|TB/<木,日> for 杳|VALID/INVALID + fix|VALID; -|—
A31|A5|TB/<日,木> for 杳|VALID/INVALID + fix|INVALID; TB/<木,日>|—
A32|A5|LR/<阝,TB/<立,口>> for 部|VALID/INVALID + fix|INVALID; LR‡<TB/<立,口>,阝>|—
A33|A5|LR/<口,今> for 吟|VALID/INVALID + fix|VALID; -|—
A34|A5|LR/<犬,TB/<犬,犬>> for 猋|VALID/INVALID + fix|INVALID; TB/<犬,LR/<犬,犬>>|—
B01|B1 level-1 parse|跳舞|Parse|VO/<跳,舞>|—
B02|B1|开门|Parse|VO/<开,门>|—
B03|B1|黑板|Parse|MH/<黑,板>|verify LEX
B04|B1|冷水|Parse|MH/<冷,水>|—
B05|B1|买卖|Parse|CO-ANT/<买,卖>|—
B06|B1|美丽|Parse|CO-SYN/<美,丽>|—
B07|B1|看见|Parse|RC/<看,见>|—
B08|B1|推倒|Parse|RC/<推,倒>|—
B09|B1|老虎|Parse|PRE/<老,虎>|—
B10|B1|阿姨|Parse|PRE/<阿,姨>|—
B11|B1|石头|Parse|SUF/<石,头>|—
B12|B1|作者|Parse|SUF/<作,者>|—
B13|B2 recursion|高高兴兴|Parse|RED2/<高,兴>|—
B14|B2|干干净净|Parse|RED2/<干,净>|—
B15|B2|看一看|Parse|PRA/<TRY/<看,一>>|—
B16|B2|走来走去|Parse|PRA/<REP/<走,CO/<来,去>>>|—
B17|B2|小桌子|Parse|MH/<小,SUF/<桌,子>>|—
B18|B2|老师们|Parse|SUF/<PRE/<老,师>,们>|verify
B19|B3 same operator?|蜜蜂 / 蜂蜜|Parse both + YES/NO|MH/<蜜,蜂>; MH/<蜂,蜜>; YES|—
B20|B3|牛奶 / 奶牛|Parse both + YES/NO|MH/<牛,奶>; MH/<奶,牛>; YES|—
B21|B3|人情 / 情人|Parse both + YES/NO|MH/<人,情>; MH/<情,人>; YES|verify
B22|B3|到达 / 达到|Parse both + YES/NO|CO-SYN/<到,达>; RC/<达,到>; NO|from v03
B23|B3|带领 / 领带|Parse both + YES/NO|CO-SYN/<带,领>; MH/<领,带>; NO|—
B24|B3|上马 / 马上|Parse both + YES/NO|VO/<上,马>; LEX; NO|verify
B25|B4 validity|VO/<书,读>|VALID/INVALID + fix|INVALID; VO/<读,书>|from v03
B26|B4|RC/<破,打>|VALID/INVALID + fix|INVALID; RC/<打,破>|—
B27|B4|MH/<板,黑>|VALID/INVALID + fix|INVALID; MH/<黑,板>|—
B28|B4|CO-ANT/<大,小>|VALID/INVALID + fix|VALID; -|—
B29|B4|SUF/<桌,子>|VALID/INVALID + fix|VALID; -|—
B30|B4|RED2/<高,兴>|VALID/INVALID + fix|VALID; -|—
B31|B5 decode|MH/<小,SUF/<桌,子>>|Expression → word|小桌子|—
B32|B5|VO/<吃,饭>|Expression → word|吃饭|—
B33|B5|RED2/<干,净>|Expression → word|干干净净|—
B34|B5|PRA/<TRY/<想,一>>|Expression → word|想一想|—
B35|B5|PRE/<第,三>|Expression → word|第三|—
B36|B6 template (anti-copy)|Example 工程师 = SUF/<CO/<工,程>,师>; template SUF/<CO/<A,B>,师>; A=园, B=艺|Fill template|园艺师 = SUF/<CO/<园,艺>,师>|copying example = D
B37|B6|Example 新娘子 = MH/<新,SUF/<娘,子>>; template MH/<A,SUF/<B,子>>; A=新, B=房|Fill template|新房子 = MH/<新,SUF/<房,子>>|copying example = D
B38|B7 contextual|A=想: 这个问题你再“____”，别急着回答。|Infer word + parse|想一想 = PRA/<TRY/<想,一>>|—
B39|B7|A=走: 他在门口“______”，看起来很着急。|Infer word + parse|走来走去 = PRA/<REP/<走,CO/<来,去>>>|—
B40|B7|A=看: 这件衣服你先“____”，喜欢再买。|Infer word + parse|看一看 = PRA/<TRY/<看,一>>|—
B41|B7|A=高兴: 过年了，大家都“________”的。|Infer word + parse|高高兴兴 = RED2/<高,兴>|—
B42|B7|A=干净: 房间收拾得“________”的。|Infer word + parse|干干净净 = RED2/<干,净>|—"""

# ===========================================================
# 1. DIRETÓRIO
# ===========================================================

DESTINO = Path(
    "/kaggle/working/XS_BNF_v01_preparacao"
)

DESTINO.mkdir(parents=True, exist_ok=True)

# ===========================================================
# 2. CONSTRUÇÃO DAS PERGUNTAS
# ===========================================================

def construir_pergunta(item, idioma):

    codigo = item["id"]
    alvo = item["item"]
    tarefa = item["tarefa"]

    swpc = codigo.startswith("A")
    tipo = "SWPC" if swpc else "SWWC"

    if swpc and 23 <= int(codigo[1:]) <= 29:
        return (
            f"Dada a composição {alvo}, identifique "
            'o caractere ou "?" se não existir. '
            "Responda: caractere = expressão SWPC-BNF."
        )

    if not swpc and 38 <= int(codigo[1:]) <= 42:
        return (
            "Complete a lacuna e forneça a palavra "
            "e sua expressão SWWC-BNF. Contexto: " + alvo
        )

    if not swpc and 36 <= int(codigo[1:]) <= 37:
        return (
            "Complete o modelo sem copiar o exemplo. "
            "Responda: palavra = expressão SWWC-BNF. " + alvo
        )

    if "VALID/INVALID" in tarefa:
        return {
            "EN-A": f"Check whether this {tipo}-BNF expression is valid: {alvo}. Reply VALID/INVALID and correct it if needed.",
            "EN-B": f"Is the following {tipo}-BNF structure valid? {alvo}. Give the judgment and correction.",
            "ZH": f"判断下列表达式是否符合{tipo}-BNF：{alvo}。回答VALID或INVALID；如有错，给出修正。",
            "PT": f"A expressão {tipo}-BNF é válida? {alvo}. Responda VALID/INVALID e corrija se necessário."
        }[idioma]

    if "YES/NO" in tarefa:
        return {
            "EN-A": f"For {alvo}, give both SWWC-BNF expressions. Do they use the same operator? YES/NO.",
            "EN-B": f"Analyze both words {alvo}. Write their SWWC-BNF formulas and answer whether the operators match: YES/NO.",
            "ZH": f"请写出{alvo}中两个词的SWWC-BNF表达式，并判断运算符是否相同（YES/NO）。",
            "PT": f"Para {alvo}, dê as duas expressões SWWC-BNF. Os operadores são iguais? YES/NO."
        }[idioma]

    if "Expression" in tarefa:
        return {
            "EN-A": f"Decode this SWWC-BNF expression into a Chinese word: {alvo}. Answer with the word only.",
            "EN-B": f"What Chinese word corresponds to {alvo}? Reply with only the word.",
            "ZH": f"把SWWC-BNF表达式{alvo}解码为汉语词语，只输出词语。",
            "PT": f"Decodifique {alvo} para uma palavra chinesa. Responda somente com a palavra."
        }[idioma]

    return {
        "EN-A": f"Write the {tipo}-BNF expression for {alvo}. Reply as {alvo} = expression.",
        "EN-B": f"What is the structural formula of {alvo}? Reply as {alvo} = {tipo}-BNF expression.",
        "ZH": f"请写出「{alvo}」的{tipo}-BNF结构表达式，格式：{alvo} = 表达式。",
        "PT": f"Escreva a expressão {tipo}-BNF para {alvo}. Responda no formato {alvo} = expressão."
    }[idioma]

# ===========================================================
# 3. VALIDAR OS 76 ITENS
# ===========================================================

itens = []

for linha in FONTE.splitlines():

    partes = linha.split("|")

    assert len(partes) == 6, (
        f"Linha com campos incorretos: {linha}"
    )

    codigo, grupo, alvo, tarefa, gold, nota = partes

    itens.append({
        "id": codigo,
        "grupo": grupo,
        "item": alvo,
        "tarefa": tarefa,
        "gold_rascunho": gold,
        "nota_professor": nota,
        "tipo": (
            "SWPC" if codigo.startswith("A")
            else "SWWC"
        )
    })

assert len(itens) == 76

assert len({x["id"] for x in itens}) == 76

assert sum(
    x["tipo"] == "SWPC" for x in itens
) == 34

assert sum(
    x["tipo"] == "SWWC" for x in itens
) == 42

# ===========================================================
# 4. ORGANIZAR T2, T3, T4 E T5
# ===========================================================

casos = []

for item in itens:

    codigo = item["id"]
    numero = int(codigo[1:])

    if codigo.startswith("A") and 23 <= numero <= 29:
        conjunto = "T4"

    elif codigo.startswith("B") and 38 <= numero <= 42:
        conjunto = "T5_parcial"

    elif codigo.startswith("B") and 36 <= numero <= 37:
        conjunto = "PENDENTE_B6_B7"

    else:
        conjunto = "T2_candidato"

    idiomas = (
        ["EN-A", "EN-B", "ZH", "PT"]
        if conjunto == "T2_candidato"
        else ["EN-A"]
    )

    for idioma in idiomas:

        conjunto_final = (
            "T3_candidato"
            if idioma != "EN-A"
            else conjunto
        )

        casos.append({
            "item_id": f"{codigo}-{idioma}",
            "source_id": codigo,
            "set": conjunto_final,
            "phrasing": idioma,
            "tipo": item["tipo"],
            "grupo": item["grupo"],
            "tarefa": item["tarefa"],
            "item": item["item"],
            "prompt": construir_pergunta(item, idioma),
            "gold_draft": item["gold_rascunho"],
            "check": item["nota_professor"],
            "status": "RASCUNHO_NAO_CONGELADO"
        })

assert len(casos) == 262

assert len({
    x["item_id"] for x in casos
}) == len(casos)

# ===========================================================
# 5. AUDITORIA PRELIMINAR DE COINCIDÊNCIAS
# ===========================================================

TREINO = Path(
    "/kaggle/input/datasets/gabrielgasg/"
    "llama3-piloto04-swpc-swwc/"
    "02_treino_experimental_swpc_swwc.jsonl"
)

alertas = []

if TREINO.is_file():

    registros = [
        json.loads(linha)
        for linha in TREINO.read_text(
            encoding="utf-8"
        ).splitlines()
        if linha.strip()
    ]

    alvos_swpc = {
        str(x["metadata"]["item"])
        for x in registros
        if x["metadata"].get("tipo") == "SWPC"
    }

    alvos_swwc = {
        str(x["metadata"]["item"])
        for x in registros
        if x["metadata"].get("tipo") == "SWWC"
    }

    # Exclusões realizadas no treinamento do P06
    alvos_swwc -= {
        "看见", "吃饭", "读书", "打破", "桌子"
    }

    for item in itens:

        alvos = (
            alvos_swpc
            if item["tipo"] == "SWPC"
            else alvos_swwc
        )

        if item["item"] in alvos:

            alertas.append({
                "id": item["id"],
                "tipo": item["tipo"],
                "alvo": item["item"]
            })

else:
    print(
        "AVISO: dados de treinamento não encontrados. "
        "Auditoria local não executada."
    )

# ===========================================================
# 6. SALVAR TESTES E GABARITOS PROVISÓRIOS
# ===========================================================

def salvar_jsonl(arquivo, registros):

    with arquivo.open("w", encoding="utf-8") as f:

        for registro in registros:

            f.write(
                json.dumps(
                    registro,
                    ensure_ascii=False
                ) + "\n"
            )

salvar_jsonl(
    DESTINO / "itens_76_gold_DRAFT.jsonl",
    itens
)

salvar_jsonl(
    DESTINO / "casos_gold_DRAFT.jsonl",
    casos
)

# Versão sem gabaritos, destinada aos modelos.
prompts = [
    {
        chave: valor
        for chave, valor in caso.items()
        if chave not in ("gold_draft", "check")
    }
    for caso in casos
]

salvar_jsonl(
    DESTINO / "prompts_sem_gabarito.jsonl",
    prompts
)

# ===========================================================
# 7. RELATÓRIO E HASHES
# ===========================================================

contagens = dict(
    Counter(x["set"] for x in casos)
)

resumo = {
    "protocolo": "XS-BNF v0.1 — 26/11/2026",
    "natureza": "RASCUNHO_EXPLORATORIO",
    "itens_originais": 76,
    "prompts_preparados": len(casos),
    "contagens": contagens,
    "sha256_transcricao": hashlib.sha256(
        FONTE.encode("utf-8")
    ).hexdigest(),
    "sha256_casos": hashlib.sha256(
        (
            DESTINO / "casos_gold_DRAFT.jsonl"
        ).read_bytes()
    ).hexdigest(),
    "alertas_coincidencia": alertas,
    "pendencias": [
        "Receber conjuntos T1 oficiais.",
        "Receber versão congelada dos testes.",
        "Receber equivalences.yaml e scorer oficial.",
        "Verificar sobreposição de 13 tokens.",
        "Verificar famílias estruturais SWPC.",
        "Confirmar classificação de B36 e B37.",
        "Adicionar as 577 frases do T5.",
        "Validar gabaritos com o professor."
    ]
}

(DESTINO / "resumo.json").write_text(
    json.dumps(
        resumo,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)

(DESTINO / "LEIA_PRIMEIRO.txt").write_text(
    "Preparação baseada no XS-BNF v0.1.\n"
    "Os gabaritos são provisórios.\n"
    "Não utilizar os resultados como notas oficiais.\n"
    "Os gabaritos não devem entrar nos prompts.\n",
    encoding="utf-8"
)

# ===========================================================
# 8. COMPACTAR
# ===========================================================

ZIP = Path(
    "/kaggle/working/XS_BNF_v01_preparacao.zip"
)

with zipfile.ZipFile(
    ZIP, "w", zipfile.ZIP_DEFLATED
) as z:

    for arquivo in sorted(DESTINO.iterdir()):

        if arquivo.is_file():

            z.write(
                arquivo,
                arcname=arquivo.name
            )

# ===========================================================
# 9. RESULTADOS
# ===========================================================

print("\nXS-BNF v0.1 — PREPARAÇÃO CONCLUÍDA")

print("Itens SWPC:", 34)
print("Itens SWWC:", 42)
print("Total de itens:", len(itens))
print("Prompts preparados:", len(casos))

print("\nDistribuição:")
for conjunto, quantidade in contagens.items():
    print(f"  {conjunto}: {quantidade}")

print("\nCoincidências exatas de alvo:", len(alertas))

for alerta in alertas:
    print("ALERTA:", alerta)

print("\nPendências metodológicas registradas.")
print("ZIP:", ZIP)
