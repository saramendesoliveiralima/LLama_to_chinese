# Contribuidores e dependências

Este arquivo reúne as pessoas que contribuíram diretamente para este
repositório e os projetos externos usados no processamento de dados.

## Contribuidores confirmados

- **Luan Alves Freitas** — desenvolvimento principal do projeto.
  - GitHub: [@luandkg](https://github.com/luandkg)
- **Kassio Alves** — contribuições de código e suporte à preparação de dados.
  - GitHub: [@kassioma](https://github.com/kassioma)

Os nomes acima são derivados do histórico Git e da lista oficial do projeto.
Para novas contribuições, adicione o nome e o perfil público de forma
consistente com o histórico Git.

## Dependências e dados externos

### Geração de amostras Parquet

Este projeto pode usar o utilitário externo
[`kassioma/reducaoparquet`](https://github.com/kassioma/reducaoparquet) para
gerar arquivos Parquet menores, contendo até os primeiros 500 registros de
cada arquivo de origem. O utilitário preserva as colunas e os tipos do esquema
e lê os dados em lotes para evitar carregar o arquivo completo na memória.

Essa etapa é opcional e serve apenas para preparar os dados. O pipeline do
`LLama_to_chinese` lê os arquivos Parquet colocados em `assets/parquet/`; não
depende do projeto `reducaoparquet` durante a execução.

No repositório `reducaoparquet`, baixe os arquivos de origem `corpus.parquet`
e `corpus_20.parquet` conforme as instruções do próprio projeto, coloque-os
junto de `script.py` e instale `pyarrow`:

```bash
python3 -m pip install pyarrow
```

Execute o script na pasta do projeto:

```bash
python3 script.py
```

Os arquivos de amostra serão criados na pasta `output/`, por exemplo:
`amostra_500_corpus.parquet` e `amostra_500_corpus_20.parquet`. Se um arquivo
de origem tiver menos de 500 registros, a amostra incluirá todos os registros
disponíveis. Copie os arquivos gerados para `assets/parquet/` neste repositório
para que sejam processados incrementalmente pelo pipeline.

Consulte o [README do projeto reducaoparquet](https://github.com/kassioma/reducaoparquet)
para obter os arquivos de origem e conferir as instruções atualizadas.
