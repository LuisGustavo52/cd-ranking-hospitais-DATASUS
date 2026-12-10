# Melhorias no `priorizacao_hospitais.py`

A heurística continua a mesma. O que **não** mudou:

- as 5 colunas da heurística (`CNES`, `PROC_REA`, `VAL_TOT`, `DIAS_PERM`, `MORTE`) e as 3 de apoio (`N_AIH`, `IDENT`, `MUNIC_MOV`);
- o esperado de cada AIH (média estadual do procedimento, com corte no p99 e subida na hierarquia SIGTAP quando há menos de 30 AIHs);
- a fórmula do score: 100 × média ponderada dos percentis de (O − E) em valor, dias e óbitos, com pesos de 1/3;
- o mínimo de 30 AIHs por hospital, a regra de referência ("maior volume"), K = 10, 20 e 50;
- a coleta via `pysus.ftp.sih` e a linha de comando.

Os problemas abaixo foram encontrados nos resultados reais de MG, competência 01/2024 (pasta `resultados/` do repositório).

## Limpeza

| Antes | Agora |
| --- | --- |
| O funil mostrava quantas AIHs cada regra tirou, mas não por quê | Cada etapa traz o detalhe (ex.: `VAL_TOT`: vazio/texto, zero, negativo; `IDENT`: quantas 3 e 5) |
| O funil parava na limpeza: as 120.643 AIHs limpas viravam 119.164 no ranking sem explicação | Duas etapas novas no funil: AIHs sem referência de esperado e AIHs de hospitais com menos de 30 AIHs |
| Nenhum retrato do que chegou da coleta | `diagnostico_colunas.csv`: % vazio, valores distintos, tamanhos de texto, mínimo, mediana, p99 e máximo de cada coluna, antes dos filtros |
| `CNES` ou `PROC_REA` que perdesse o zero à esquerda (lido como número) era descartado | Códigos numéricos curtos são completados com zeros (e contados) antes da validação |
| Não se sabia se a limpeza tirou muitas AIHs de um hospital específico | Coluna `pct_aih_removidas_limpeza` no ranking, e alerta quando passa de 10% |
| Valores extremos passavam sem registro | São mantidos (decisão do grupo), mas contados: `DIAS_PERM` > 365 e `VAL_TOT` > R$ 100 mil |

## Transformação (havia um erro)

**O erro:** o esperado era calculado com os valores cortados no p99, mas o observado entrava inteiro. Como a média cortada é sempre menor que a média inteira, todo hospital ganhava "excesso" positivo proporcional ao seu volume. Nos resultados de 01/2024, a soma do excesso de todos os hospitais deu **+R$ 7,7 milhões e +18,2 mil dias** (cerca de 3,7% e 3,3% do esperado), quando deveria dar perto de zero, já que o esperado é uma média.

**A correção:** o observado é cortado no mesmo limite p99 do seu procedimento antes de calcular O − E. Assim o excesso compara igual com igual e o saldo do estado fica perto de zero. Os casos acima do p99 continuam no dado e aparecem em `n_aih_acima_p99` e em `excesso_valor_bruto` (sem corte, só para leitura). Para comparar com o comportamento antigo, use `PARAMS["corrigir_vies_p99"] = False` ou veja o cenário "sem a correção do p99" na sensibilidade.

Outras melhorias:

- `referencia_procedimentos.csv`: a tabela do esperado (nível, chave SIGTAP, nº de AIHs no estado, médias e limites p99), para conferir qualquer número.
- O cálculo dos limites p99 ficou vetorizado (antes usava `transform` com `lambda`, bem mais lento).
- Novos indicadores por hospital: `excesso_*_por_aih` (intensidade), `p_obitos` e `z_obitos` (ver Modelagem).
- Cenário "referência sem o próprio hospital": o esperado de cada AIH passa a ser a média dos **outros** hospitais. Serve para ver se um hospital que domina um procedimento estava escondido por puxar a própria média.

## Modelagem

A fórmula do score não mudou. Foram acrescentadas colunas de leitura e verificações:

| Novo | Para quê |
| --- | --- |
| `pontos_valor`, `pontos_dias`, `pontos_obitos` | Quanto cada dimensão somou no score (máx. 33,3 cada) |
| `n_dimensoes_acima_p75` | Se o hospital está alto em 1, 2 ou 3 dimensões |
| `p_obitos` (teste de Poisson) e `obitos_significativo` | Chance de ver aquele número de óbitos só por acaso, dado o esperado. Separa excesso real de flutuação em hospital pequeno |
| `alertas` | Texto por hospital: poucos óbitos esperados, excesso de óbitos não significativo, ≥ 10% das AIHs removidas na limpeza, alto em uma dimensão só |
| `pct_reps_no_top20`, `posicao_p05`, `posicao_p95` | Estabilidade por bootstrap: as AIHs são reamostradas 200 vezes e o score recalculado. Mostra quantas vezes cada hospital fica no top-20 e a faixa de posições |
| `verificacoes.csv` | Checagens automáticas: saldo do excesso perto de zero, % de AIHs com esperado no nível procedimento, % de AIHs em procedimentos dominados por um hospital, top-20 puxados por óbitos com poucos óbitos esperados, estabilidade do top-20 |

## Resultados

| Inconsistência nos resultados de 01/2024 | O que mudou |
| --- | --- |
| No "excesso capturado", a regra "maior volume" ganhava da heurística (ex.: 34% × 14% do excesso de valor no top-10). Parte disso vinha do erro da transformação, que dava excesso a todo hospital grande | Com a correção, o excesso não cresce mais com o tamanho. E entrou uma medida que mostra o que a heurística busca: `razao_OE_*_selecionados`, o observado ÷ esperado do grupo escolhido (1 = igual à média de MG) |
| O teste de injeção quase não detectava nada (1,1 de 10 hospitais no top-20, em média): só alterava valor e dias, e contava só o top-20 | Agora altera as três dimensões (+30% em valor, dias e óbitos), conta top-20 e top-50 e mede a mediana de posições que os hospitais alterados sobem, na heurística e na baseline |
| A coluna de Jaccard só aparecia na linha da baseline | Aparece nas duas linhas de cada K |
| Sensibilidade sem os efeitos das escolhas de cálculo | Dois cenários novos: "referência sem o próprio hospital" e "sem a correção do p99 (versão anterior)" |

### Gráficos

| Arquivo | O que mostra |
| --- | --- |
| `grafico_top20.png` | Barras empilhadas com os pontos de valor, dias e óbitos de cada hospital; rótulo com posição, CNES, município e nº de AIHs; marca de óbitos significativos e % de estabilidade |
| `grafico_cobertura.png` | 4 painéis por K: cobertura de internações, excesso de valor capturado, O ÷ E de valor e O ÷ E de óbitos dos selecionados (heurística × baseline) |
| `grafico_dispersao.png` | Cada hospital pela razão O/E de valor × de óbitos, tamanho = nº de AIHs, top-20 numerado. Mostra por que cada um foi priorizado |
| `grafico_estabilidade.png` | % das reamostragens em que cada um dos 30 primeiros fica no top-20 (verde ≥ 80%, amarelo 50–79%, vermelho < 50%) |
| `grafico_funil.png` | AIHs removidas em cada etapa, com o motivo |

## Arquivos de saída (`resultados/`)

`diagnostico_colunas.csv`, `funil_limpeza.csv`, `referencia_procedimentos.csv`, `ranking_hospitais.csv`, `verificacoes.csv`, `avaliacao_topk.csv`, `sensibilidade.csv`, `teste_injecao.csv` e os 5 gráficos acima.

Para o dashboard (`dashboard/app.py`), o pipeline também grava `indicadores_hospitais.csv` (indicadores de todos os hospitais), `hospital_procedimento.csv` (excesso por hospital e procedimento) e `metadados.json` (fonte, período e parâmetros). Nenhum deles muda o cálculo.

## O que conferir quando rodar com os dados reais

1. Em `verificacoes.csv`, o saldo do excesso de valor e de dias deve ficar perto de 0% (antes era cerca de +3,7% e +3,3%).
2. Em `sensibilidade.csv`, o cenário "sem a correção do p99" mostra quanto o top-20 mudou com a correção.
3. Se menos de 50% do top-20 ficar no top-20 em metade das reamostragens, o ranking está instável: vale juntar mais meses (`--meses 1 2 3`).
4. Hospitais no top-20 com o alerta "excesso de óbitos não significativo" devem ser citados com cautela no relatório.

## Teste

O script foi rodado de ponta a ponta com uma base sintética no mesmo formato e volume do RD de MG (122.143 AIHs, 430 hospitais, 1.500 procedimentos, 571 AIHs com `IDENT` 5 e 929 com `VAL_TOT` zero) e com registros defeituosos de propósito (CNES sem zero à esquerda, valores vazios, `MORTE` = 9, permanência negativa, N_AIH duplicado, procedimento sem referência). Nessa base, o saldo do excesso caiu de +5,0% (versão anterior) para −0,5%. Os números reais só aparecem rodando com os dados do DATASUS.
