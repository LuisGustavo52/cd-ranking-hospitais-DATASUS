# Priorização de Hospitais para Análise de Internações no SUS

Trabalho Final de Ciência de Dados · IFSULDEMINAS – Campus Machado · Prof. Dr. Emerson A. Carvalho
Alunos: Enrique Rocha Lobo da Silva, João Henrique Souza Almeida, Pedro Bitencourt Mendes Souza e Luís Gustavo Teodoro da Silva.

Heurística que ordena os hospitais de Minas Gerais pelo **excesso de valor, permanência e óbitos em relação ao esperado para os procedimentos que cada um realiza**, com dados do SIH/SUS (DATASUS) obtidos pelo PySUS. O resultado é apresentado em um dashboard em Streamlit.

## Estrutura

```
priorizacao_hospitais.py   pipeline: coleta -> limpeza -> transformação -> modelagem -> resultados
requirements.txt           dependências do pipeline (PySUS)
MELHORIAS.md               o que foi corrigido e melhorado em cada etapa
dicionario_sih_rd.csv      dicionário das colunas do SIH/SUS (grupo RD)
resultados/                dados gerados (CSV, JSON e gráficos PNG) - lidos pelo dashboard
dashboard/app.py           dashboard em Streamlit
dashboard/requirements.txt dependências do dashboard (não inclui o PySUS)
.streamlit/config.toml     tema do dashboard
```

## 1. Gerar os resultados

```bash
pip install -r requirements.txt
python priorizacao_hospitais.py --pysus --uf MG --ano 2024 --meses 1
```

Também aceita arquivos já baixados: `python priorizacao_hospitais.py RDMG2401.parquet`.

Arquivos gerados em `resultados/`:

| Arquivo | Conteúdo |
| --- | --- |
| `ranking_hospitais.csv` | Ranking final: score, pontos por dimensão, motivo, alertas, estabilidade e indicadores |
| `indicadores_hospitais.csv` | Indicadores de todos os hospitais (usado pelo dashboard para recalcular) |
| `hospital_procedimento.csv` | Excesso de cada hospital em cada procedimento (drill-down do dashboard) |
| `referencia_procedimentos.csv` | Esperado de cada procedimento (média, limite p99, nº de AIHs no estado) |
| `funil_limpeza.csv`, `diagnostico_colunas.csv` | Limpeza: o que cada regra removeu e retrato das colunas |
| `verificacoes.csv` | Checagens automáticas do modelo |
| `avaliacao_topk.csv`, `sensibilidade.csv`, `teste_injecao.csv` | Avaliação contra a regra "maior volume" |
| `metadados.json` | Fonte, período, data de execução e parâmetros |
| `grafico_*.png` | Gráficos estáticos para o relatório |

## 2. Rodar o dashboard localmente

```bash
pip install -r dashboard/requirements.txt
streamlit run dashboard/app.py
```

O dashboard só lê a pasta `resultados/`. Depois de rodar o pipeline, faça commit dessa pasta para o dashboard publicado mostrar os dados novos.

## Heurística em uma linha

`score = 100 × média ponderada (pesos 1/3) dos percentis de (observado − esperado) em valor, dias e óbitos`, só para hospitais com 30 ou mais AIHs. Comparação com a regra de referência: os K hospitais com mais internações.
