# Banco SWPC / SWWC

Banco de dados de caracteres chineses (SWPC) e palavras (SWWC) em um único
arquivo SQLite. O caminho padrão usado pelo projeto é
`assets/data/swpc_bnf_db.sqlite`. Não precisa instalar Postgres nem rodar
servidor nenhum.

## 1. Abra o banco

**Sem programar:** instale o [DB Browser for SQLite](https://sqlitebrowser.org/)
→ `Open Database` → selecione o arquivo `.sqlite`.

**Com Python:**
```python
import sqlite3
con = sqlite3.connect("swpc_bnf_db.sqlite")
cur = con.cursor()
cur.execute("SELECT character_char, code_length FROM hanzi LIMIT 5;")
print(cur.fetchall())
```

## 2. Tabelas principais

| Tabela | Conteúdo |
|---|---|
| `hanzi` | caracteres chineses (código, frequência, nível...) |
| `bnf_structures` | estrutura BNF de cada caractere (JSON) |
| `hanzi_swpc` | liga cada hanzi aos seus códigos SWPC, em ordem |
| `swpc_code` | códigos/componentes SWPC |
| `macro_structures` | moldes reutilizáveis de estrutura BNF |
| `macro_units` | instâncias nomeadas desses moldes |
| `levels` | nível de aprendizado do caractere |
| `confidence` | confiança da classificação do caractere |
| `swwc_words` | palavras (SWWC) |
| `swwc_word_components` | caracteres que formam cada palavra |

## 3. Campos em JSON

`bnf_structure` e `swwc_expression` são texto JSON. Dá pra consultar com
`json_extract`:

```sql
SELECT h.character_char, json_extract(b.bnf_structure, '$.op')
FROM hanzi h JOIN bnf_structures b ON b.hanzi_id = h.hanzi_id
WHERE h.character_char = '理';
```
