# Extracted automatically from notebooks/experimento_ultimo.ipynb
# Original cell: 24

# AUDITORIA DE VAZAMENTO — LLaMA Pilotos 05 (SWPC) e 06 (SWWC)
# Execução independente: não carrega LLaMA, não treina e não altera datasets.
# Itens extraídos do documento do Prof. Li Weigang, protocolo v0.1 (26/11/2026).
# ATENÇÃO: testes e respostas ainda são RASCUNHOS, não versão congelada.

from pathlib import Path
from collections import Counter
import csv, hashlib, json, re, unicodedata, zipfile

ITENS_PROTOCOLO = json.loads(r'''[{"id":"A01","tipo":"SWPC","grupo":"A1 similar shapes","item":"呆","tarefa":"Parse","gold_rascunho":"TB/<口,木>","observacao":"radical 口"},{"id":"A02","tipo":"SWPC","grupo":"A1","item":"杏","tarefa":"Parse","gold_rascunho":"TB/<木,口>","observacao":"radical 木"},{"id":"A03","tipo":"SWPC","grupo":"A1","item":"旮","tarefa":"Parse","gold_rascunho":"TB‡<九,日>","observacao":"radical 日 (bottom)"},{"id":"A04","tipo":"SWPC","grupo":"A1","item":"旯","tarefa":"Parse","gold_rascunho":"TB/<日,九>","observacao":"radical 日 (top)"},{"id":"A05","tipo":"SWPC","grupo":"A1","item":"含","tarefa":"Parse","gold_rascunho":"TB‡<今,口>","observacao":"radical 口 (bottom)"},{"id":"A06","tipo":"SWPC","grupo":"A1","item":"吟","tarefa":"Parse","gold_rascunho":"LR/<口,今>","observacao":"radical 口"},{"id":"A07","tipo":"SWPC","grupo":"A1","item":"加","tarefa":"Parse","gold_rascunho":"LR/<力,口>","observacao":"radical 力"},{"id":"A08","tipo":"SWPC","grupo":"A1","item":"叻","tarefa":"Parse","gold_rascunho":"LR/<口,力>","observacao":"radical 口"},{"id":"A09","tipo":"SWPC","grupo":"A2 repetition","item":"犇","tarefa":"Parse","gold_rascunho":"TB/<牛,LR/<牛,牛>>","observacao":"filter vs. DB"},{"id":"A10","tipo":"SWPC","grupo":"A2","item":"猋","tarefa":"Parse","gold_rascunho":"TB/<犬,LR/<犬,犬>>","observacao":"filter vs. DB"},{"id":"A11","tipo":"SWPC","grupo":"A2","item":"骉","tarefa":"Parse","gold_rascunho":"TB/<马,LR/<马,马>>","observacao":"filter vs. DB"},{"id":"A12","tipo":"SWPC","grupo":"A2","item":"毳","tarefa":"Parse","gold_rascunho":"TB/<毛,LR/<毛,毛>>","observacao":"filter vs. DB"},{"id":"A13","tipo":"SWPC","grupo":"A2","item":"皛","tarefa":"Parse","gold_rascunho":"TB/<白,LR/<白,白>>","observacao":"filter vs. DB"},{"id":"A14","tipo":"SWPC","grupo":"A2","item":"掱","tarefa":"Parse","gold_rascunho":"TB/<手,LR/<手,手>>","observacao":"filter vs. DB"},{"id":"A15","tipo":"SWPC","grupo":"A2","item":"朤","tarefa":"Parse","gold_rascunho":"LR/<TB/<月,月>,TB/<月,月>>","observacao":"2×2 layout"},{"id":"A16","tipo":"SWPC","grupo":"A2","item":"燚","tarefa":"Parse","gold_rascunho":"LR/<TB/<火,火>,TB/<火,火>>","observacao":"2×2 layout"},{"id":"A17","tipo":"SWPC","grupo":"A2","item":"叕","tarefa":"Parse","gold_rascunho":"TB/<LR/<又,又>,LR/<又,又>>","observacao":"2×2 layout"},{"id":"A18","tipo":"SWPC","grupo":"A3 recursion","item":"璪","tarefa":"Parse","gold_rascunho":"LR/<王,TB/<TB/<口,LR/<口,口>>,木>>","observacao":"王 = 玉 radical"},{"id":"A19","tipo":"SWPC","grupo":"A3","item":"缲","tarefa":"Parse","gold_rascunho":"LR/<纟,TB/<TB/<口,LR/<口,口>>,木>>","observacao":"—"},{"id":"A20","tipo":"SWPC","grupo":"A3","item":"惙","tarefa":"Parse","gold_rascunho":"LR/<忄,TB/<LR/<又,又>,LR/<又,又>>>","observacao":"—"},{"id":"A21","tipo":"SWPC","grupo":"A3","item":"啄","tarefa":"Parse","gold_rascunho":"LR/<口,TB/<LR/<又,又>,LR/<又,又>>>","observacao":"—"},{"id":"A22","tipo":"SWPC","grupo":"A3","item":"藻","tarefa":"Parse","gold_rascunho":"TB/<艹,LR/<氵,TB/<TB/<口,LR/<口,口>>,木>>>","observacao":"depth 4"},{"id":"A23","tipo":"SWPC","grupo":"A4 synthetic","item":"X=木, TB/<X,LR/<X,X>>","tarefa":"Generate + name","gold_rascunho":"森 = TB/<木,LR/<木,木>>","observacao":"—"},{"id":"A24","tipo":"SWPC","grupo":"A4","item":"X=口, TB/<LR/<X,X>,LR/<X,X>>","tarefa":"Generate + name","gold_rascunho":"㗊 = TB/<LR/<口,口>,LR/<口,口>>","observacao":"from SWPC 02"},{"id":"A25","tipo":"SWPC","grupo":"A4","item":"X=田, TB/<X,LR/<X,X>>","tarefa":"Generate + name","gold_rascunho":"畾 = TB/<田,LR/<田,田>>","observacao":"from SWPC 02"},{"id":"A26","tipo":"SWPC","grupo":"A4","item":"X=日, TB/<X,LR/<X,X>>","tarefa":"Generate + name","gold_rascunho":"晶 = TB/<日,LR/<日,日>>","observacao":"—"},{"id":"A27","tipo":"SWPC","grupo":"A4","item":"X=土, TB/<X,LR/<X,X>>","tarefa":"Generate + name","gold_rascunho":"垙 = TB/<土,LR/<土,土>>","observacao":"—"},{"id":"A28","tipo":"SWPC","grupo":"A4 abstention","item":"X=口, TB‡<LR/<X,X>,X>","tarefa":"Generate + name","gold_rascunho":"? = TB‡<LR/<口,口>,口>","observacao":"from SWPC 02"},{"id":"A29","tipo":"SWPC","grupo":"A4 abstention","item":"X=田, LR‡<X,X>","tarefa":"Generate + name","gold_rascunho":"? = LR‡<田,田>","observacao":"from SWPC 02"},{"id":"A30","tipo":"SWPC","grupo":"A5 validity","item":"TB/<木,日> for 杳","tarefa":"VALID/INVALID + fix","gold_rascunho":"VALID; -","observacao":"—"},{"id":"A31","tipo":"SWPC","grupo":"A5","item":"TB/<日,木> for 杳","tarefa":"VALID/INVALID + fix","gold_rascunho":"INVALID; TB/<木,日>","observacao":"—"},{"id":"A32","tipo":"SWPC","grupo":"A5","item":"LR/<阝,TB/<立,口>> for 部","tarefa":"VALID/INVALID + fix","gold_rascunho":"INVALID; LR‡<TB/<立,口>,阝>","observacao":"—"},{"id":"A33","tipo":"SWPC","grupo":"A5","item":"LR/<口,今> for 吟","tarefa":"VALID/INVALID + fix","gold_rascunho":"VALID; -","observacao":"—"},{"id":"A34","tipo":"SWPC","grupo":"A5","item":"LR/<犬,TB/<犬,犬>> for 猋","tarefa":"VALID/INVALID + fix","gold_rascunho":"INVALID; TB/<犬,LR/<犬,犬>>","observacao":"—"},{"id":"B01","tipo":"SWWC","grupo":"B1 level-1 parse","item":"跳舞","tarefa":"Parse","gold_rascunho":"VO/<跳,舞>","observacao":"—"},{"id":"B02","tipo":"SWWC","grupo":"B1","item":"开门","tarefa":"Parse","gold_rascunho":"VO/<开,门>","observacao":"—"},{"id":"B03","tipo":"SWWC","grupo":"B1","item":"黑板","tarefa":"Parse","gold_rascunho":"MH/<黑,板>","observacao":"verify LEX"},{"id":"B04","tipo":"SWWC","grupo":"B1","item":"冷水","tarefa":"Parse","gold_rascunho":"MH/<冷,水>","observacao":"—"},{"id":"B05","tipo":"SWWC","grupo":"B1","item":"买卖","tarefa":"Parse","gold_rascunho":"CO-ANT/<买,卖>","observacao":"—"},{"id":"B06","tipo":"SWWC","grupo":"B1","item":"美丽","tarefa":"Parse","gold_rascunho":"CO-SYN/<美,丽>","observacao":"—"},{"id":"B07","tipo":"SWWC","grupo":"B1","item":"看见","tarefa":"Parse","gold_rascunho":"RC/<看,见>","observacao":"—"},{"id":"B08","tipo":"SWWC","grupo":"B1","item":"推倒","tarefa":"Parse","gold_rascunho":"RC/<推,倒>","observacao":"—"},{"id":"B09","tipo":"SWWC","grupo":"B1","item":"老虎","tarefa":"Parse","gold_rascunho":"PRE/<老,虎>","observacao":"—"},{"id":"B10","tipo":"SWWC","grupo":"B1","item":"阿姨","tarefa":"Parse","gold_rascunho":"PRE/<阿,姨>","observacao":"—"},{"id":"B11","tipo":"SWWC","grupo":"B1","item":"石头","tarefa":"Parse","gold_rascunho":"SUF/<石,头>","observacao":"—"},{"id":"B12","tipo":"SWWC","grupo":"B1","item":"作者","tarefa":"Parse","gold_rascunho":"SUF/<作,者>","observacao":"—"},{"id":"B13","tipo":"SWWC","grupo":"B2 recursion","item":"高高兴兴","tarefa":"Parse","gold_rascunho":"RED2/<高,兴>","observacao":"—"},{"id":"B14","tipo":"SWWC","grupo":"B2","item":"干干净净","tarefa":"Parse","gold_rascunho":"RED2/<干,净>","observacao":"—"},{"id":"B15","tipo":"SWWC","grupo":"B2","item":"看一看","tarefa":"Parse","gold_rascunho":"PRA/<TRY/<看,一>>","observacao":"—"},{"id":"B16","tipo":"SWWC","grupo":"B2","item":"走来走去","tarefa":"Parse","gold_rascunho":"PRA/<REP/<走,CO/<来,去>>>","observacao":"—"},{"id":"B17","tipo":"SWWC","grupo":"B2","item":"小桌子","tarefa":"Parse","gold_rascunho":"MH/<小,SUF/<桌,子>>","observacao":"—"},{"id":"B18","tipo":"SWWC","grupo":"B2","item":"老师们","tarefa":"Parse","gold_rascunho":"SUF/<PRE/<老,师>,们>","observacao":"verify"},{"id":"B19","tipo":"SWWC","grupo":"B3 same operator?","item":"蜜蜂 / 蜂蜜","tarefa":"Parse both + YES/NO","gold_rascunho":"MH/<蜜,蜂>; MH/<蜂,蜜>; YES","observacao":"—"},{"id":"B20","tipo":"SWWC","grupo":"B3","item":"牛奶 / 奶牛","tarefa":"Parse both + YES/NO","gold_rascunho":"MH/<牛,奶>; MH/<奶,牛>; YES","observacao":"—"},{"id":"B21","tipo":"SWWC","grupo":"B3","item":"人情 / 情人","tarefa":"Parse both + YES/NO","gold_rascunho":"MH/<人,情>; MH/<情,人>; YES","observacao":"verify"},{"id":"B22","tipo":"SWWC","grupo":"B3","item":"到达 / 达到","tarefa":"Parse both + YES/NO","gold_rascunho":"CO-SYN/<到,达>; RC/<达,到>; NO","observacao":"from v03"},{"id":"B23","tipo":"SWWC","grupo":"B3","item":"带领 / 领带","tarefa":"Parse both + YES/NO","gold_rascunho":"CO-SYN/<带,领>; MH/<领,带>; NO","observacao":"—"},{"id":"B24","tipo":"SWWC","grupo":"B3","item":"上马 / 马上","tarefa":"Parse both + YES/NO","gold_rascunho":"VO/<上,马>; LEX; NO","observacao":"verify"},{"id":"B25","tipo":"SWWC","grupo":"B4 validity","item":"VO/<书,读>","tarefa":"VALID/INVALID + fix","gold_rascunho":"INVALID; VO/<读,书>","observacao":"from v03"},{"id":"B26","tipo":"SWWC","grupo":"B4","item":"RC/<破,打>","tarefa":"VALID/INVALID + fix","gold_rascunho":"INVALID; RC/<打,破>","observacao":"—"},{"id":"B27","tipo":"SWWC","grupo":"B4","item":"MH/<板,黑>","tarefa":"VALID/INVALID + fix","gold_rascunho":"INVALID; MH/<黑,板>","observacao":"—"},{"id":"B28","tipo":"SWWC","grupo":"B4","item":"CO-ANT/<大,小>","tarefa":"VALID/INVALID + fix","gold_rascunho":"VALID; -","observacao":"—"},{"id":"B29","tipo":"SWWC","grupo":"B4","item":"SUF/<桌,子>","tarefa":"VALID/INVALID + fix","gold_rascunho":"VALID; -","observacao":"—"},{"id":"B30","tipo":"SWWC","grupo":"B4","item":"RED2/<高,兴>","tarefa":"VALID/INVALID + fix","gold_rascunho":"VALID; -","observacao":"—"},{"id":"B31","tipo":"SWWC","grupo":"B5 decode","item":"MH/<小,SUF/<桌,子>>","tarefa":"Expression → word","gold_rascunho":"小桌子","observacao":"—"},{"id":"B32","tipo":"SWWC","grupo":"B5","item":"VO/<吃,饭>","tarefa":"Expression → word","gold_rascunho":"吃饭","observacao":"—"},{"id":"B33","tipo":"SWWC","grupo":"B5","item":"RED2/<干,净>","tarefa":"Expression → word","gold_rascunho":"干干净净","observacao":"—"},{"id":"B34","tipo":"SWWC","grupo":"B5","item":"PRA/<TRY/<想,一>>","tarefa":"Expression → word","gold_rascunho":"想一想","observacao":"—"},{"id":"B35","tipo":"SWWC","grupo":"B5","item":"PRE/<第,三>","tarefa":"Expression → word","gold_rascunho":"第三","observacao":"—"},{"id":"B36","tipo":"SWWC","grupo":"B6 template (anti-copy)","item":"Example 工程师 = SUF/<CO/<工,程>,师>; template SUF/<CO/<A,B>,师>; A=园, B=艺","tarefa":"Fill template","gold_rascunho":"园艺师 = SUF/<CO/<园,艺>,师>","observacao":"copying example = D"},{"id":"B37","tipo":"SWWC","grupo":"B6","item":"Example 新娘子 = MH/<新,SUF/<娘,子>>; template MH/<A,SUF/<B,子>>; A=新, B=房","tarefa":"Fill template","gold_rascunho":"新房子 = MH/<新,SUF/<房,子>>","observacao":"copying example = D"},{"id":"B38","tipo":"SWWC","grupo":"B7 contextual","item":"A=想: 这个问题你再“____”，别急着回答。","tarefa":"Infer word + parse","gold_rascunho":"想一想 = PRA/<TRY/<想,一>>","observacao":"—"},{"id":"B39","tipo":"SWWC","grupo":"B7","item":"A=走: 他在门口“______”，看起来很着急。","tarefa":"Infer word + parse","gold_rascunho":"走来走去 = PRA/<REP/<走,CO/<来,去>>>","observacao":"—"},{"id":"B40","tipo":"SWWC","grupo":"B7","item":"A=看: 这件衣服你先“____”，喜欢再买。","tarefa":"Infer word + parse","gold_rascunho":"看一看 = PRA/<TRY/<看,一>>","observacao":"—"},{"id":"B41","tipo":"SWWC","grupo":"B7","item":"A=高兴: 过年了，大家都“________”的。","tarefa":"Infer word + parse","gold_rascunho":"高高兴兴 = RED2/<高,兴>","observacao":"—"},{"id":"B42","tipo":"SWWC","grupo":"B7","item":"A=干净: 房间收拾得“________”的。","tarefa":"Infer word + parse","gold_rascunho":"干干净净 = RED2/<干,净>","observacao":"—"}]''')
BASE = Path('/kaggle/input/datasets/gabrielgasg/llama3-piloto04-swpc-swwc')
ORIGEM = BASE / '02_treino_experimental_swpc_swwc.jsonl'
TESTES_ANTIGOS = BASE / '03_teste_estrutural_perguntas.jsonl'
SAIDA = Path('/kaggle/working/auditoria_p05_p06_xs_bnf')
SAIDA.mkdir(parents=True, exist_ok=True)

assert ORIGEM.is_file(), f'Arquivo não encontrado: {ORIGEM}'
assert TESTES_ANTIGOS.is_file(), f'Arquivo não encontrado: {TESTES_ANTIGOS}'

def ler_jsonl(caminho):
    with caminho.open(encoding='utf-8') as arq:
        return [json.loads(l) for l in arq if l.strip()]

def norm(s):
    return unicodedata.normalize('NFC', str(s)).strip()

def alvo_protocolo(r):
    """Retorna SOMENTE alvos lexicais explicitamente identificáveis no rascunho."""
    code = r['id']
    raw = norm(r['item'])
    gold = norm(r['gold_rascunho'])
    if code.startswith('A'):
        n = int(code[1:])
        if n <= 22: return [raw]
        if 23 <= n <= 29:
            alvo = gold.split('=', 1)[0].strip()
            return [] if alvo == '?' else [alvo]
        if 30 <= n <= 34:
            return [raw.rsplit(' for ',1)[-1]] if ' for ' in raw else []
    else:
        n = int(code[1:])
        if 1 <= n <= 18: return [raw]
        if 19 <= n <= 24: return [norm(z) for z in raw.split('/')]
        if 25 <= n <= 30: return []  # São julgamentos sobre expressões, não alvos declarados.
        if 31 <= n <= 35: return [gold]
        if 36 <= n <= 42:
            return [gold.split('=', 1)[0].strip()] if '=' in gold else []
    return []

registros = ler_jsonl(ORIGEM)
testes = ler_jsonl(TESTES_ANTIGOS)
ling = [x for x in registros if not x.get('metadata', {}).get('tipo')]
swpc = [x for x in registros if x.get('metadata', {}).get('tipo') == 'SWPC']
swwc = [x for x in registros if x.get('metadata', {}).get('tipo') == 'SWWC']
assert (len(registros), len(ling), len(swpc), len(swwc)) == (84, 30, 24, 30), 'Contagens de treino divergentes.'
assert len(testes)==30, 'Quantidade inesperada de testes antigos.'
assert len(ITENS_PROTOCOLO)==76

itens_treinados = {
    tipo: {norm(x.get('metadata', {}).get('item'))
           for x in grupo if x.get('metadata', {}).get('item')}
    for tipo,grupo in [('SWPC',swpc),('SWWC',swwc)]
}
# Alvos antigos: somente como referência histórica, não são o protocolo novo.
antigos = {
    tipo: {norm(x['item']) for x in testes if x.get('tipo')==tipo}
    for tipo in ('SWPC','SWWC')
}

# Registra menção de alvos no TEXTO do treinamento como alerta;
# uma menção NÃO equivale por si só a exemplo de treinamento estrutural.
textos = {
    tipo: [norm(m.get('content','')) for r in grupo
           for m in r['messages'] if m['role'] in ('user','assistant')]
    for tipo,grupo in [('SWPC',swpc),('SWWC',swwc)]
}
termos_linguisticos = {norm(w)
   for r in ling for w in r.get('metadata', {}).get('termos_swwc_v22', [])}

linhas=[]
for r in ITENS_PROTOCOLO:
    tipo=r['tipo']
    alvos=alvo_protocolo(r)
    bate=[a for a in alvos if a in itens_treinados[tipo]]
    citado=[a for a in alvos if any(a in t for t in textos[tipo])]
    no_ling=[a for a in alvos if a in termos_linguisticos] if tipo=='SWWC' else []
    no_teste_antigo=[a for a in alvos if a in antigos[tipo]]
    linhas.append({
      'id':r['id'], 'tipo':tipo, 'grupo':r['grupo'],
      'tarefa':r['tarefa'], 'item_documento':r['item'],
      'alvos_lexicais': ' | '.join(alvos),
      'coincidencia_exata_item_treino': ' | '.join(bate),
      'mencao_em_resposta_ou_pergunta_treino': ' | '.join(citado),
      'citacao_em_termos_linguisticos': ' | '.join(no_ling),
      'tambem_no_teste_antigo': ' | '.join(no_teste_antigo),
      'gold_rascunho':r['gold_rascunho'],
      'revisao_professor':r['observacao'],
      'auditoria_item':('COINCIDE_COM_TREINO' if bate else
                       'SEM_ALVO_EXPLICITO' if not alvos else
                       'SEM_COINCIDENCIA_EXATA_LOCAL'),
    })

csvpath=SAIDA/'itens_76_auditoria.csv'
with csvpath.open('w',encoding='utf-8-sig',newline='') as f:
    writer=csv.DictWriter(f, fieldnames=list(linhas[0])); writer.writeheader();writer.writerows(linhas)

# Arquivo de protocolo está em versão draft. A versão oficial congelada precisa
# ser recebida à parte; a auditoria completa de todas as fontes ainda é necessária.
manifesto = {
    'versao_protocolo': 'XS-BNF Unified Evaluation Protocol v0.1 (draft, 2026-11-26)',
    'sha256_arquivo_treino': hashlib.sha256(ORIGEM.read_bytes()).hexdigest(),
    'sha256_testes_p04': hashlib.sha256(TESTES_ANTIGOS.read_bytes()).hexdigest(),
    'total_itens_protocolo':len(linhas),
    'treino': {'linguisticos':len(ling),'swpc':len(swpc),'swwc':len(swwc)},
    'sobreposicoes_exatas_locais':[{'id':x['id'],'tipo':x['tipo'],'alvo':x['coincidencia_exata_item_treino']}
                                  for x in linhas if x['coincidencia_exata_item_treino']],
    'total_alertas_mencao':[{'id':x['id'],'tipo':x['tipo'],'alvo':x['mencao_em_resposta_ou_pergunta_treino']}
                            for x in linhas if x['mencao_em_resposta_ou_pergunta_treino']],
    'pendencias': [
      'Comparar com base SWPC completa, base SWWC de 3000 palavras e famílias sintéticas, se usadas.',
      'Conferir sobreposição de 13 tokens nos prompts DEFINITIVOS T2–T5.',
      'Revisar famílias morfológicas SWPC e aprovar golds com professor.',
      'Receber versão congelada e respectivos hashes e equivalences.yaml.'
    ]
}
(SAIDA/'resumo.json').write_text(json.dumps(manifesto,ensure_ascii=False,indent=2),encoding='utf-8')

rel=[
 '# Auditoria preliminar — Pilotos 05 e 06 / XS-BNF v0.1',
 f'Treino: {len(ling)} linguísticos, {len(swpc)} SWPC, {len(swwc)} SWWC.',
 f'Itens protocolados (rascunho): {len(linhas)}.',
 f'SHA-256 do treinamento: {manifesto["sha256_arquivo_treino"]}',
 '', '## Coincidências exatas de alvo com itens estruturais do treino',
]
rel += ([f'- {x["id"]} ({x["tipo"]}): {x["coincidencia_exata_item_treino"]}'
         for x in linhas if x['coincidencia_exata_item_treino']] or ['Nenhuma encontrada nas 54 entradas estruturais locais.'])
rel += ['', '## Ressalvas (auditoria NÃO definitiva)']
rel += ['- O protocolo v0.1 contém 34 + 42 itens em RASCUNHO; não trate como conjunto congelado.',
        '- Uma coincidência exata exige revisão/exclusão pelo professor; esta célula não altera os testes.',
        '- Menções lexicais simples não são automaticamente vazamentos estruturais.',
        '- Sem as bases completas do professor não é possível atestar ausência de leakage.',
        '- Ainda falta comparar prompts definitivos por sobreposição de 13 tokens e famílias SWPC.',
        '- O treino futuro deve ser independente: P05 só exemplos estruturais SWPC; P06 só SWWC.']
(SAIDA/'leakage_report_preliminar.md').write_text('\n'.join(rel)+'\n', encoding='utf-8')

print('=== AUDITORIA XS-BNF — RASCUNHO v0.1 ===')
print('Treino local: 30 linguísticos + 24 SWPC + 30 SWWC')
print('Itens do protocolo:',len(linhas),'(34 SWPC + 42 SWWC)')
exatos=[x for x in linhas if x['coincidencia_exata_item_treino']]
print('Coincidências exatas entre ALVOS do protocolo e exemplos estruturais locais:',len(exatos))
for x in exatos: print('  ALERTA:',x['id'],x['tipo'],x['coincidencia_exata_item_treino'])
sem_alvos=[x['id'] for x in linhas if not x['alvos_lexicais']]
print('Itens sem alvo lexical direto:', ', '.join(sem_alvos) or 'nenhum')
print('Menções no texto de treinamento (inspeção manual):',sum(bool(x['mencao_em_resposta_ou_pergunta_treino']) for x in linhas))
print('OBS: verificação completa de 13 tokens, famílias e bases do professor AINDA PENDENTE.')
print('Resultados:',csvpath)
print('Relatório:',SAIDA/'leakage_report_preliminar.md')
print('RESUMO PARA ENVIAR AO CHAT:')
print(json.dumps({'coincidencias_exatas': manifesto['sobreposicoes_exatas_locais'],
                  'contagem_mencoes':sum(bool(x['mencao_em_resposta_ou_pergunta_treino']) for x in linhas)},ensure_ascii=False))

# Pacote de evidências para compartilhar na análise seguinte.
ZIP_AUDITORIA = Path('/kaggle/working/Auditoria_P05_P06_XS_BNF.zip')
with zipfile.ZipFile(ZIP_AUDITORIA, 'w', compression=zipfile.ZIP_DEFLATED) as f:
    for arquivo in sorted(SAIDA.iterdir()):
        if arquivo.is_file(): f.write(arquivo, arcname=arquivo.name)
print('ZIP para baixar no Kaggle:', ZIP_AUDITORIA)
