#!/usr/bin/env python3
"""
priorizacao_hospitais.py
========================
Heuristica de priorizacao de hospitais para analise - SIH/SUS (grupo RD) via PySUS.

Ideia central: comparar o que cada hospital REALMENTE registrou com o que seria
ESPERADO para os mesmos procedimentos (padronizacao indireta por PROC_REA).
Um hospital sobe no ranking quando acumula EXCESSO de
    - valor pago (VAL_TOT),
    - dias de permanencia (DIAS_PERM),
    - obitos (MORTE),
em relacao a media estadual dos procedimentos que ele realizou.

    score = 100 x media ponderada dos percentis de (O - E) em valor, dias e obitos

Colunas usadas pela heuristica (5): CNES, PROC_REA, VAL_TOT, DIAS_PERM, MORTE
Colunas usadas so na limpeza/relatorio (3): N_AIH, IDENT, MUNIC_MOV

Etapas: COLETA -> LIMPEZA -> TRANSFORMACAO -> MODELAGEM -> RESULTADOS

Melhorias desta versao (a heuristica e as decisoes continuam as mesmas; ver MELHORIAS.md):
  Limpeza       diagnostico das colunas, padronizacao de codigos, motivo de cada remocao,
                perda de AIHs por hospital e funil completo ate o ranking.
  Transformacao corrige o vies do corte p99 (observado e esperado cortados no mesmo limite),
                conta AIHs sem referencia, guarda a tabela de referencia e o excesso bruto.
  Modelagem     pontos por dimensao, teste estatistico de obitos (Poisson), alertas de
                confiabilidade, verificacoes automaticas e estabilidade por bootstrap.
  Resultados    razao O/E dos selecionados, teste de resposta nas 3 dimensoes,
                cenarios novos na sensibilidade e graficos reescritos.

Uso
---
  python priorizacao_hospitais.py --pysus --uf MG --ano 2024 --meses 1 2 3
  python priorizacao_hospitais.py arquivo1.parquet [arquivo2.parquet ...]
  # ou, no seu codigo, com o DataFrame que o PySUS ja retornou:
  from priorizacao_hospitais import executar
  executar(df)

Saidas em resultados/ (ver MELHORIAS.md para o que cada arquivo contem); os arquivos
indicadores_hospitais.csv, hospital_procedimento.csv e metadados.json alimentam o dashboard
(streamlit run dashboard/app.py).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from math import exp, lgamma, log
from pathlib import Path

import numpy as np
import pandas as pd

COLUNAS = ["N_AIH", "IDENT", "CNES", "MUNIC_MOV", "PROC_REA", "DIAS_PERM", "VAL_TOT", "MORTE"]
DIMENSOES = ["valor", "dias", "obitos"]
NOME_DIM = {"valor": "Valor (R$)", "dias": "Permanência (dias)", "obitos": "Óbitos"}
COR_DIM = {"valor": "#2563eb", "dias": "#16a34a", "obitos": "#dc2626"}

PARAMS = {
    "min_aih_hospital": 30,   # hospital so entra no ranking com >= 30 AIHs no periodo
    "min_aih_referencia": 30, # media de um procedimento so vale com >= 30 AIHs no estado
    "winsor_pct": 0.99,       # corta extremos de DIAS_PERM/VAL_TOT (p99 do procedimento)
    "pesos": {"valor": 1 / 3, "dias": 1 / 3, "obitos": 1 / 3},
    "ks": [10, 20, 50],
    # novos (nao mudam a formula do score)
    "corrigir_vies_p99": True,  # observado cortado no mesmo p99 do esperado ao calcular o excesso
    "alfa_obitos": 0.05,        # nivel do teste de Poisson para "excesso de obitos significativo"
    "min_obitos_esperados": 5,  # abaixo disso o excesso de obitos e pouco confiavel
    "bootstrap_reps": 200,      # repeticoes para medir a estabilidade do ranking
    "seed": 42,
}
SAIDA = Path("resultados")
VAZIOS = {"", "nan", "None", "NaN"}


# =============================================================================
# 1. COLETA
# =============================================================================
def coletar_pysus(uf: str, ano: int, meses: list[int]) -> pd.DataFrame:
    """Baixa os arquivos RD do SIH via o endpoint FTP usado pelo PySUS."""
    import pysus

    partes = []
    for mes in meses:
        parametros = {
            "state": uf,
            "year": ano,
            "month": mes,
            "group": "RD",
            "source": "origin",
        }
        arquivos = pysus.ftp.sih(**parametros, download=False)
        if not arquivos:
            continue

        dados = pysus.ftp.sih(**parametros, as_dataframe=True)
        if not dados.empty:
            partes.append(dados[[c for c in COLUNAS if c in dados]])

    if not partes:
        raise RuntimeError(
            f"Nenhum arquivo SIH do grupo RD foi encontrado para {uf}, "
            f"{ano}, nos meses {meses}."
        )
    return pd.concat(partes, ignore_index=True)


def coletar_arquivos(caminhos: list[str]) -> pd.DataFrame:
    partes = []
    for c in caminhos:
        p = Path(c)
        d = pd.read_csv(p, dtype=str) if p.suffix.lower() == ".csv" else pd.read_parquet(p)
        partes.append(d[[c for c in COLUNAS if c in d]])
    return pd.concat(partes, ignore_index=True)


# =============================================================================
# 2. LIMPEZA
# =============================================================================
def _texto(s: pd.Series) -> pd.Series:
    return s.astype("string").str.strip().fillna("")


def diagnosticar(bruto: pd.DataFrame) -> pd.DataFrame:
    """Retrato das 8 colunas ANTES de qualquer filtro: o que chegou da coleta."""
    linhas = []
    for c in COLUNAS:
        if c not in bruto:
            linhas.append({"coluna": c, "presente": False})
            continue
        s = _texto(bruto[c])
        num = pd.to_numeric(s, errors="coerce")
        vc = s.value_counts()
        linha = {
            "coluna": c, "presente": True,
            "pct_vazio": round(s.isin(VAZIOS).mean() * 100, 3),
            "n_distintos": int(s.nunique()),
            "tamanhos_de_texto": ", ".join(str(t) for t in sorted(s.str.len().unique())[:6]),
            "valores_mais_comuns": "; ".join(f"{k}={v / len(s):.1%}" for k, v in vc.head(4).items()),
        }
        if c in ("DIAS_PERM", "VAL_TOT", "MORTE"):
            linha.update({"pct_nao_numerico": round(num.isna().mean() * 100, 3),
                          "min": num.min(), "mediana": num.median(), "p99": num.quantile(0.99), "max": num.max()})
        linhas.append(linha)
    return pd.DataFrame(linhas)


def limpar(bruto: pd.DataFrame) -> tuple[pd.DataFrame, list, pd.Series, dict]:
    """Mesmas regras da versao anterior + padronizacao de codigos e registro do motivo
    de cada remocao. Valores extremos NAO sao removidos (decisao mantida)."""
    df = bruto[[c for c in COLUNAS if c in bruto]].copy()
    for c in df.columns:
        df[c] = _texto(df[c])

    # padronizacao (nao remove nada): codigos numericos com zeros a esquerda perdidos
    ajustes = {}
    for col, tam in (("CNES", 7), ("PROC_REA", 10)):
        curto = df[col].str.fullmatch(r"\d+") & (df[col].str.len() < tam)
        ajustes[f"{col} completado com zeros a esquerda"] = int(curto.sum())
        df.loc[curto, col] = df.loc[curto, col].str.zfill(tam)

    funil = [("registros brutos", len(df), "")]
    cnes_original = df["CNES"].copy()

    def passo(nome, mascara, detalhe=""):
        nonlocal df
        df = df[mascara]
        funil.append((nome, len(df), detalhe))

    ident = df["IDENT"].value_counts()
    passo("so AIH principal (IDENT = 1)", df["IDENT"] == "1",
          "; ".join(f"IDENT {k}: {v}" for k, v in ident.items() if k != "1"))
    passo("sem N_AIH duplicado", ~df["N_AIH"].duplicated(keep="first"))
    passo("CNES preenchido (7 digitos)", df["CNES"].str.fullmatch(r"\d{7}"))
    passo("PROC_REA valido (10 digitos)", df["PROC_REA"].str.fullmatch(r"\d{10}"))

    for c in ("DIAS_PERM", "VAL_TOT", "MORTE"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    d = df["DIAS_PERM"]
    passo("DIAS_PERM numerico e >= 0", d >= 0, f"vazio/texto: {int(d.isna().sum())}; negativo: {int((d < 0).sum())}")
    v = df["VAL_TOT"]
    passo("VAL_TOT numerico e > 0", v > 0,
          f"vazio/texto: {int(v.isna().sum())}; zero: {int((v == 0).sum())}; negativo: {int((v < 0).sum())}")
    m = df["MORTE"]
    passo("MORTE em {0, 1}", m.isin([0, 1]), f"outros valores: {int((~m.isin([0, 1])).sum())}")

    # perda por hospital: % das AIHs (validas de CNES) que a limpeza tirou
    total_h = cnes_original[cnes_original.str.fullmatch(r"\d{7}")].value_counts()
    ficou_h = df["CNES"].value_counts().reindex(total_h.index, fill_value=0)
    perda_hospital = ((1 - ficou_h / total_h) * 100).round(2).rename("pct_aih_removidas_limpeza")

    # sinalizacoes (mantidas no dado, so contadas)
    ajustes["DIAS_PERM > 365 (mantidas)"] = int((df["DIAS_PERM"] > 365).sum())
    ajustes["VAL_TOT > R$ 100 mil (mantidas)"] = int((df["VAL_TOT"] > 100_000).sum())
    return df.reset_index(drop=True), funil, perda_hospital, ajustes


# =============================================================================
# 3. TRANSFORMACAO  (AIH -> valor esperado -> indicadores por hospital)
# =============================================================================
NIVEIS = [("procedimento", 10), ("forma_org", 6), ("subgrupo", 4), ("grupo", 2)]


def esperado_por_aih(df: pd.DataFrame, min_n: int, p: float) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Esperado de cada AIH = media estadual do seu procedimento, com os valores cortados
    no p99 do procedimento. Procedimento com < min_n AIHs no estado -> sobe na hierarquia
    SIGTAP: forma de organizacao (6 dig.), subgrupo (4), grupo (2).

    Correcao: guarda o LIMITE p99 usado em cada AIH. O excesso passa a comparar o
    observado cortado no mesmo limite com o esperado cortado (antes o observado vinha
    inteiro e o esperado cortado, o que somava excesso positivo a todo hospital,
    proporcional ao volume)."""
    df = df.copy()
    novas = ["esp_dias", "esp_valor", "esp_obitos", "lim_dias", "lim_valor"]
    for col in novas:
        df[col] = np.nan
    df["nivel_ref"] = ""
    df["chave_ref"] = ""
    tabelas = []
    for nome, k in NIVEIS:
        chave = df["PROC_REA"].str[:k]
        g = df.groupby(chave)
        n = g.size()
        q = g[["DIAS_PERM", "VAL_TOT"]].quantile(p)
        lim_d, lim_v = chave.map(q["DIAS_PERM"]), chave.map(q["VAL_TOT"])
        tmp = pd.DataFrame({"k": chave, "d": df["DIAS_PERM"].clip(upper=lim_d),
                            "v": df["VAL_TOT"].clip(upper=lim_v), "m": df["MORTE"]})
        ref = tmp.groupby("k").agg(esp_dias=("d", "mean"), esp_valor=("v", "mean"), esp_obitos=("m", "mean"))
        ref["n_aih_estado"] = n
        ref["lim_dias"], ref["lim_valor"] = q["DIAS_PERM"], q["VAL_TOT"]
        ref = ref[ref["n_aih_estado"] >= min_n]
        falta = df["esp_dias"].isna() & chave.isin(ref.index)
        for col in novas:
            df.loc[falta, col] = chave[falta].map(ref[col])
        df.loc[falta, "nivel_ref"] = nome
        df.loc[falta, "chave_ref"] = chave[falta]
        usados = ref.loc[ref.index.isin(chave[falta].unique())].copy()
        usados.insert(0, "nivel", nome)
        tabelas.append(usados)
    sem_ref = int(df["esp_dias"].isna().sum())
    df = df.dropna(subset=["esp_dias"]).copy()
    df["acima_p99"] = ((df["VAL_TOT"] > df["lim_valor"]) | (df["DIAS_PERM"] > df["lim_dias"])).astype(int)
    referencia = pd.concat(tabelas).rename_axis("chave").reset_index()
    return df, referencia, sem_ref


def ajustar_observado(df: pd.DataFrame, corrigir: bool) -> pd.DataFrame:
    df = df.copy()
    if corrigir:
        df["valor_aj"] = df["VAL_TOT"].clip(upper=df["lim_valor"])
        df["dias_aj"] = df["DIAS_PERM"].clip(upper=df["lim_dias"])
    else:  # comportamento da versao anterior (para comparacao na sensibilidade)
        df["valor_aj"] = df["VAL_TOT"]
        df["dias_aj"] = df["DIAS_PERM"]
    return df


def esperado_sem_proprio_hospital(df: pd.DataFrame, min_n: int) -> tuple[pd.DataFrame, float]:
    """Cenario de sensibilidade: o esperado de cada AIH e a media dos OUTROS hospitais
    (leave-one-out). Mostra se hospitais que dominam um procedimento estao 'escondidos'
    por puxarem a propria referencia. Retorna tambem a % de AIHs em procedimentos
    onde um unico hospital tem >= 50% das AIHs do estado."""
    df = df.copy()
    pares = {"esp_valor": "valor_aj", "esp_dias": "dias_aj", "esp_obitos": "MORTE"}
    gk = df.groupby("chave_ref")
    gkh = df.groupby(["chave_ref", "CNES"])
    n_k = gk["CNES"].transform("size")
    n_kh = gkh["CNES"].transform("size")
    resto = n_k - n_kh
    ok = resto >= min_n
    for esp, obs in pares.items():
        s_k = gk[obs].transform("sum")
        s_kh = gkh[obs].transform("sum")
        df.loc[ok, esp] = ((s_k - s_kh) / resto)[ok]
    dominados = float(((n_kh / n_k) >= 0.5).mean() * 100)
    return df, dominados


def poisson_sf(o: float, e: float) -> float:
    """P(X >= o) para X ~ Poisson(e): chance de ver o ou mais obitos so por acaso."""
    o = int(round(o))
    if o <= 0:
        return 1.0
    if e <= 0:
        return 0.0
    cdf = sum(exp(k * log(e) - e - lgamma(k + 1)) for k in range(o))
    return float(min(1.0, max(0.0, 1.0 - cdf)))


def indicadores_hospital(df: pd.DataFrame) -> pd.DataFrame:
    h = df.groupby("CNES").agg(
        municipio=("MUNIC_MOV", "first"),
        n_aih=("PROC_REA", "size"),
        n_proc_distintos=("PROC_REA", "nunique"),
        obs_valor=("VAL_TOT", "sum"), obs_valor_aj=("valor_aj", "sum"), esp_valor=("esp_valor", "sum"),
        obs_dias=("DIAS_PERM", "sum"), obs_dias_aj=("dias_aj", "sum"), esp_dias=("esp_dias", "sum"),
        obs_obitos=("MORTE", "sum"), esp_obitos=("esp_obitos", "sum"),
        n_aih_acima_p99=("acima_p99", "sum"),
    )
    for d in DIMENSOES:
        obs = h["obs_obitos"] if d == "obitos" else h[f"obs_{d}_aj"]
        h[f"razao_{d}"] = (obs / h[f"esp_{d}"]).round(3)          # O/E (1 = dentro do esperado)
        h[f"excesso_{d}"] = (obs - h[f"esp_{d}"]).round(2)        # O-E (R$, dias, obitos)
        h[f"excesso_{d}_por_aih"] = (h[f"excesso_{d}"] / h["n_aih"]).round(3)
    h["excesso_valor_bruto"] = (h["obs_valor"] - h["esp_valor"]).round(2)  # sem o corte p99, so para leitura
    h["perm_media"] = (h["obs_dias"] / h["n_aih"]).round(2)
    h["valor_medio"] = (h["obs_valor"] / h["n_aih"]).round(2)
    h["p_obitos"] = [poisson_sf(o, e) for o, e in zip(h["obs_obitos"], h["esp_obitos"])]
    h["z_obitos"] = ((h["obs_obitos"] - h["esp_obitos"]) / np.sqrt(h["esp_obitos"].clip(lower=1e-9))).round(2)
    return h


# =============================================================================
# 4. MODELAGEM  (funcao de pontuacao - formula inalterada)
# =============================================================================
def pontuar(h: pd.DataFrame, pesos: dict, min_aih: int) -> pd.DataFrame:
    """score = soma_d  peso_d * percentil(excesso_d), com score em [0, 100]."""
    r = h[h["n_aih"] >= min_aih].copy()
    total = sum(pesos.values())
    r["score"] = 0.0
    for d in DIMENSOES:
        r[f"pct_{d}"] = r[f"excesso_{d}"].rank(pct=True)
        r[f"pontos_{d}"] = (100 * pesos[d] / total * r[f"pct_{d}"]).round(2)
        r["score"] += pesos[d] / total * r[f"pct_{d}"]
    r["score"] = (r["score"] * 100).round(2)
    r["principal_motivo"] = r[[f"pct_{d}" for d in DIMENSOES]].idxmax(axis=1).str.replace("pct_", "excesso de ")
    r["n_dimensoes_acima_p75"] = (r[[f"pct_{d}" for d in DIMENSOES]] >= 0.75).sum(axis=1)
    r = r.sort_values(["score", "n_aih"], ascending=False)
    r["posicao"] = np.arange(1, len(r) + 1)
    return r


def baseline(h: pd.DataFrame, min_aih: int) -> pd.DataFrame:
    r = h[h["n_aih"] >= min_aih].sort_values("n_aih", ascending=False).copy()
    r["posicao"] = np.arange(1, len(r) + 1)
    return r


def alertas(r: pd.DataFrame) -> pd.DataFrame:
    """Colunas de leitura: nao mudam o score, dizem o quanto confiar em cada posicao."""
    r = r.copy()
    r["obitos_significativo"] = (r["p_obitos"] < PARAMS["alfa_obitos"]) & (r["excesso_obitos"] > 0)
    avisos = []
    for _, x in r.iterrows():
        a = []
        if x["principal_motivo"] == "excesso de obitos" and x["esp_obitos"] < PARAMS["min_obitos_esperados"]:
            a.append("poucos obitos esperados")
        if x["principal_motivo"] == "excesso de obitos" and not x["obitos_significativo"]:
            a.append("excesso de obitos nao significativo")
        if x.get("pct_aih_removidas_limpeza", 0) >= 10:
            a.append(">=10% das AIHs removidas na limpeza")
        if x["n_dimensoes_acima_p75"] <= 1 and x["posicao"] <= 50:
            a.append("alto em so 1 dimensao")
        avisos.append("; ".join(a))
    r["alertas"] = avisos
    return r


def bootstrap_estabilidade(df: pd.DataFrame, rank: pd.DataFrame, pesos: dict, k: int,
                           reps: int, seed: int) -> pd.DataFrame:
    """Reamostra as AIHs (bootstrap de Poisson) e recalcula excesso e score dos mesmos
    hospitais. Mede quantas vezes cada hospital fica no top-K e a faixa de posicoes.
    O esperado fica fixo (efeito de reamostrar a referencia estadual e desprezivel)."""
    rng = np.random.default_rng(seed)
    hosp = rank.index.to_numpy()
    d = df[df["CNES"].isin(hosp)]
    codigo = pd.Categorical(d["CNES"], categories=hosp).codes
    H = len(hosp)
    obs = {"valor": d["valor_aj"].to_numpy(), "dias": d["dias_aj"].to_numpy(), "obitos": d["MORTE"].to_numpy()}
    esp = {x: d[f"esp_{x}"].to_numpy() for x in DIMENSOES}
    total = sum(pesos.values())
    posicoes = np.empty((reps, H), dtype=np.int32)
    for i in range(reps):
        w = rng.poisson(1.0, len(d))
        score = np.zeros(H)
        for x in DIMENSOES:
            exc = np.bincount(codigo, w * obs[x], H) - np.bincount(codigo, w * esp[x], H)
            score += pesos[x] / total * pd.Series(exc).rank(pct=True).to_numpy()
        ordem = np.argsort(-score, kind="stable")
        pos = np.empty(H, dtype=np.int32)
        pos[ordem] = np.arange(1, H + 1)
        posicoes[i] = pos
    return pd.DataFrame({
        f"pct_reps_no_top{k}": ((posicoes <= k).mean(axis=0) * 100).round(1),
        "posicao_p05": np.percentile(posicoes, 5, axis=0).astype(int),
        "posicao_mediana": np.median(posicoes, axis=0).astype(int),
        "posicao_p95": np.percentile(posicoes, 95, axis=0).astype(int),
    }, index=pd.Index(hosp, name="CNES"))


def verificacoes(h_todos: pd.DataFrame, rank: pd.DataFrame, df: pd.DataFrame, dominados: float, k: int) -> pd.DataFrame:
    """Checagens automaticas do que chegou a modelagem. 'ok' = False pede atencao."""
    linhas = []

    def add(nome, valor, ok, leitura):
        linhas.append({"verificacao": nome, "valor": valor, "ok": bool(ok), "como_ler": leitura})

    for d in DIMENSOES:
        obs = h_todos["obs_obitos"] if d == "obitos" else h_todos[f"obs_{d}_aj"]
        saldo = (obs.sum() - h_todos[f"esp_{d}"].sum()) / h_todos[f"esp_{d}"].sum() * 100
        add(f"saldo do excesso de {d} no estado (% do esperado)", round(saldo, 3), abs(saldo) < 1,
            "perto de 0: o esperado e uma media, entao o excesso total do estado deve se anular")
    nivel = (df["nivel_ref"] == "procedimento").mean() * 100
    add("AIHs com esperado no nivel procedimento (%)", round(nivel, 2), nivel >= 90,
        "abaixo de 90%: juntar mais meses")
    add("AIHs em procedimento dominado por 1 hospital (>= 50%) (%)", round(dominados, 2), dominados < 15,
        "alto: ver o cenario 'referencia sem o proprio hospital' na sensibilidade")
    cobertas = rank["n_aih"].sum() / h_todos["n_aih"].sum() * 100
    add("AIHs em hospitais do ranking (%)", round(cobertas, 2), cobertas >= 90, "")
    add("hospitais no ranking", len(rank), len(rank) >= k, "")
    add("score sem valores vazios", int(rank["score"].isna().sum()), rank["score"].notna().all(), "")
    top = rank.head(k)
    poucos = int(((top["principal_motivo"] == "excesso de obitos") & (top["esp_obitos"] < PARAMS["min_obitos_esperados"])).sum())
    add(f"top-{k} puxados por obitos com < {PARAMS['min_obitos_esperados']} obitos esperados", poucos, poucos == 0,
        "esses hospitais podem estar no topo por acaso")
    sig = int(top["obitos_significativo"].sum())
    add(f"top-{k} com excesso de obitos significativo (p < {PARAMS['alfa_obitos']})", sig, True, "informativo")
    est = rank.head(k)[f"pct_reps_no_top{k}"]
    add(f"top-{k} que ficam no top-{k} em >= 50% do bootstrap", int((est >= 50).sum()), (est >= 50).mean() >= 0.5,
        "baixo: ranking instavel, juntar mais meses")
    return pd.DataFrame(linhas)


# =============================================================================
# 5. RESULTADOS  (avaliacao, comparacao com a regra de referencia, sensibilidade)
# =============================================================================
def _metricas_topk(sel: pd.DataFrame, todos: pd.DataFrame) -> dict:
    m = {
        "cobertura_aih_pct": sel["n_aih"].sum() / todos["n_aih"].sum() * 100,
        "cobertura_valor_pct": sel["obs_valor"].sum() / todos["obs_valor"].sum() * 100,
    }
    for d in DIMENSOES:
        pos = todos[f"excesso_{d}"].clip(lower=0).sum()
        m[f"excesso_{d}_capturado_pct"] = sel[f"excesso_{d}"].clip(lower=0).sum() / pos * 100 if pos else np.nan
    for d in DIMENSOES:  # intensidade do desvio do grupo selecionado (1 = igual ao esperado)
        obs = sel["obs_obitos"] if d == "obitos" else sel[f"obs_{d}_aj"]
        m[f"razao_OE_{d}_selecionados"] = obs.sum() / sel[f"esp_{d}"].sum()
    return {k: round(v, 3) for k, v in m.items()}


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 3) if a | b else 1.0


def avaliar(rank: pd.DataFrame, base: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    linhas = []
    for k in ks:
        j = jaccard(rank.head(k).index, base.head(k).index)
        for nome, r in [("heuristica", rank), ("baseline_volume", base)]:
            linhas.append({"K": k, "metodo": nome, **_metricas_topk(r.head(k), rank),
                           "jaccard_heuristica_x_baseline": j})
    return pd.DataFrame(linhas)


def sensibilidade(h: pd.DataFrame, h_loo: pd.DataFrame, h_sem_corr: pd.DataFrame, k: int) -> pd.DataFrame:
    m = PARAMS["min_aih_hospital"]
    ref = pontuar(h, PARAMS["pesos"], m)
    base = baseline(h, m)
    cenarios = {
        "pesos iguais (padrao)": (h, {"valor": 1, "dias": 1, "obitos": 1}, m),
        "foco financeiro 2:1:1": (h, {"valor": 2, "dias": 1, "obitos": 1}, m),
        "foco permanencia 1:2:1": (h, {"valor": 1, "dias": 2, "obitos": 1}, m),
        "foco obitos 1:1:2": (h, {"valor": 1, "dias": 1, "obitos": 2}, m),
        "sem obitos 1:1:0": (h, {"valor": 1, "dias": 1, "obitos": 0}, m),
        "min 50 AIHs": (h, PARAMS["pesos"], 50),
        "min 100 AIHs": (h, PARAMS["pesos"], 100),
        "referencia sem o proprio hospital": (h_loo, PARAMS["pesos"], m),
        "sem a correcao do p99 (versao anterior)": (h_sem_corr, PARAMS["pesos"], m),
    }
    linhas = []
    for nome, (hh, pesos, min_aih) in cenarios.items():
        r = pontuar(hh, pesos, min_aih)
        comum = ref.index.intersection(r.index)
        spearman = ref.loc[comum, "posicao"].rank().corr(r.loc[comum, "posicao"].rank())
        linhas.append({"cenario": nome, "hospitais_no_ranking": len(r),
                       f"jaccard_top{k}_vs_padrao": jaccard(ref.head(k).index, r.head(k).index),
                       "spearman_vs_padrao": round(spearman, 3),
                       f"jaccard_top{k}_vs_baseline": jaccard(base.head(k).index, r.head(k).index)})
    return pd.DataFrame(linhas)


def teste_injecao(df: pd.DataFrame, rank0: pd.DataFrame, k: int = 20, n_hosp: int = 10, fator: float = 1.3,
                  repeticoes: int = 20, seed: int = 0) -> pd.DataFrame:
    """Teste de resposta: sorteia n_hosp hospitais do ranking, aumenta em `fator` o valor,
    a permanencia E os obitos deles, e mede se sobem. O esperado estadual fica fixo,
    para isolar o efeito da alteracao."""
    rng = np.random.default_rng(seed)
    elegiveis = rank0.index.to_numpy()
    b0 = baseline(indicadores_hospital(df), PARAMS["min_aih_hospital"])
    linhas = []
    for i in range(repeticoes):
        alvo = list(rng.choice(elegiveis, size=min(n_hosp, len(elegiveis)), replace=False))
        d = df.copy()
        msk = d["CNES"].isin(alvo)
        d.loc[msk, "VAL_TOT"] *= fator
        d.loc[msk, "DIAS_PERM"] = (d.loc[msk, "DIAS_PERM"] * fator).round()
        for c in alvo:  # +30% de obitos: AIHs sem obito do hospital viram obito
            idx = d.index[(d["CNES"] == c) & (d["MORTE"] == 0)]
            o = d.loc[d["CNES"] == c, "MORTE"].sum()
            e = d.loc[d["CNES"] == c, "esp_obitos"].sum()
            extra = min(len(idx), int(round((fator - 1) * max(o, e))))
            if extra > 0:
                d.loc[rng.choice(idx, extra, replace=False), "MORTE"] = 1
        d = ajustar_observado(d, PARAMS["corrigir_vies_p99"])
        h = indicadores_hospital(d)
        r = pontuar(h, PARAMS["pesos"], PARAMS["min_aih_hospital"])
        b = baseline(h, PARAMS["min_aih_hospital"])
        linhas.append({
            "repeticao": i + 1,
            f"heuristica_achou_no_top{k}": len(set(alvo) & set(r.head(k).index)),
            f"baseline_achou_no_top{k}": len(set(alvo) & set(b.head(k).index)),
            "heuristica_achou_no_top50": len(set(alvo) & set(r.head(50).index)),
            "baseline_achou_no_top50": len(set(alvo) & set(b.head(50).index)),
            "heuristica_posicoes_subidas_mediana": float(np.median(rank0.loc[alvo, "posicao"] - r.loc[alvo, "posicao"])),
            "baseline_posicoes_subidas_mediana": float(np.median(b0.loc[alvo, "posicao"] - b.loc[alvo, "posicao"])),
        })
    return pd.DataFrame(linhas)


# ---------------------------------------------------------------------------
# Graficos
# ---------------------------------------------------------------------------
def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
        return plt
    except ImportError:
        print("matplotlib nao instalado: graficos pulados")
        return None


def graficos(rank: pd.DataFrame, base: pd.DataFrame, funil: pd.DataFrame, k: int) -> None:
    plt = _plt()
    if plt is None:
        return
    ks_marcados = PARAMS["ks"]

    # 1. Funil de limpeza: quantas AIHs cada etapa tirou
    f = funil.iloc[1:].copy()
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(f) + 1.6))
    y = np.arange(len(f))[::-1]
    ax.barh(y, f["removidos"], color=["#dc2626" if r > 0 else "#e2e8f0" for r in f["removidos"]])
    ax.set_yticks(y, f["etapa"])
    for yi, (_, x) in zip(y, f.iterrows()):
        n = f"{int(x['removidos']):,}".replace(",", ".")
        ax.text(x["removidos"], yi, f"  −{n}  ({x['detalhe']})" if x["removidos"] else "  nenhuma", va="center",
                fontsize=8, color="#334155")
    ax.set_xlim(0, max(1, f["removidos"].max()) * 2.2)
    ax.set_xlabel("AIHs removidas na etapa")
    ini, fim = int(funil["registros"].iloc[0]), int(funil["registros"].iloc[-1])
    br = lambda x: f"{x:,}".replace(",", ".")
    ax.set_title(f"Funil: de {br(ini)} AIHs, {br(fim)} ({fim / ini:.1%}) chegam ao ranking",
                 loc="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_funil.png", dpi=150)

    # 2. Top 20: pontos por dimensao
    top = rank.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 8))
    esq = np.zeros(len(top))
    for d in DIMENSOES:
        ax.barh(range(len(top)), top[f"pontos_{d}"], left=esq, color=COR_DIM[d], label=NOME_DIM[d], height=0.7)
        esq += top[f"pontos_{d}"].to_numpy()
    rotulos = [f"{p}º  CNES {c} · mun. {m} · {n} AIHs" for p, c, m, n in
               zip(top["posicao"], top.index, top["municipio"], top["n_aih"])]
    ax.set_yticks(range(len(top)), rotulos, fontsize=9)
    for i, (_, x) in enumerate(top.iterrows()):
        extra = "  óbitos sig." if x["obitos_significativo"] else ""
        extra += f"  estável {x[f'pct_reps_no_top{k}']:.0f}%"
        ax.text(x["score"] + 0.5, i, f"{x['score']:.1f}{extra}", va="center", fontsize=8)
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Score (0–100) = soma dos pontos de cada dimensão (máx. 33,3 cada)")
    ax.set_title("Top 20 hospitais priorizados e o que levou cada um ao topo", loc="left", fontweight="bold", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_top20.png", dpi=150)

    # 3. Dispersao: por que cada hospital foi priorizado
    fig, ax = plt.subplots(figsize=(9, 7))
    sel = rank.index.isin(rank.head(20).index)
    tam = 15 + 200 * rank["n_aih"] / rank["n_aih"].max()
    ax.scatter(rank.loc[~sel, "razao_valor"], rank.loc[~sel, "razao_obitos"], s=tam[~sel],
               color="#cbd5e1", edgecolor="#94a3b8", lw=0.5, label="demais hospitais")
    ax.scatter(rank.loc[sel, "razao_valor"], rank.loc[sel, "razao_obitos"], s=tam[sel],
               color="#f59e0b", edgecolor="#92400e", lw=0.8, label="top 20")
    for c, x in rank.head(20).iterrows():
        ax.annotate(str(x["posicao"]), (x["razao_valor"], x["razao_obitos"]), fontsize=8,
                    xytext=(4, 3), textcoords="offset points")
    ax.axvline(1, color="#64748b", lw=1, ls="--")
    ax.axhline(1, color="#64748b", lw=1, ls="--")
    ax.set_xlabel("Valor: observado ÷ esperado (1 = como a média de MG)")
    ax.set_ylabel("Óbitos: observado ÷ esperado")
    ax.set_title("Quadrante de cima à direita: gasta mais e tem mais óbitos que o esperado\n"
                 "(tamanho do ponto = nº de AIHs; número = posição no ranking)", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="upper left")
    lim_y = max(rank["razao_obitos"].quantile(0.99), rank.head(20)["razao_obitos"].max())
    ax.set_ylim(0, max(2.5, lim_y * 1.1))
    ax.set_xlim(max(0, rank["razao_valor"].quantile(0.005) * 0.9), rank["razao_valor"].quantile(0.995) * 1.1)
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_dispersao.png", dpi=150)

    # 4. Heuristica x baseline em funcao de K
    kk = np.arange(1, min(100, len(rank)) + 1)
    paineis = [("cobertura_aih_pct", "Cobertura de internações (%)", None),
               ("excesso_valor_capturado_pct", "Excesso de valor capturado (%)", None),
               ("razao_OE_valor_selecionados", "Valor dos selecionados: O ÷ E", 1),
               ("razao_OE_obitos_selecionados", "Óbitos dos selecionados: O ÷ E", 1)]
    fig, eixos = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (met, tit, ref) in zip(eixos.ravel(), paineis):
        for nome, r, cor in [("Heurística", rank, "#2563eb"), ("Baseline (maior volume)", base, "#9ca3af")]:
            ax.plot(kk, [_metricas_topk(r.head(x), rank)[met] for x in kk], label=nome, color=cor, lw=2)
        if ref is not None:
            ax.axhline(ref, color="#64748b", lw=1, ls="--")
        for x in ks_marcados:
            ax.axvline(x, color="#e2e8f0", lw=1, zorder=0)
        ax.set_title(tit, loc="left", fontweight="bold")
        ax.set_xlabel("K hospitais selecionados")
    eixos[0, 0].legend(frameon=False)
    fig.suptitle("Heurística × maior volume: a baseline cobre mais internações; a heurística escolhe hospitais "
                 "mais acima do esperado", x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_cobertura.png", dpi=150)

    # 5. Estabilidade (bootstrap)
    top30 = rank.head(30).iloc[::-1]
    col = f"pct_reps_no_top{k}"
    fig, ax = plt.subplots(figsize=(9, 8))
    cores = ["#16a34a" if v >= 80 else "#f59e0b" if v >= 50 else "#dc2626" for v in top30[col]]
    ax.barh(range(len(top30)), top30[col], color=cores)
    ax.set_yticks(range(len(top30)), [f"{p}º  {c}" for p, c in zip(top30["posicao"], top30.index)], fontsize=8)
    for i, (_, x) in enumerate(top30.iterrows()):
        ax.text(x[col] + 1, i, f"{x[col]:.0f}%  (posição {x['posicao_p05']}–{x['posicao_p95']})", va="center",
                fontsize=8)
    ax.axvline(50, color="#64748b", ls="--", lw=1)
    ax.set_xlim(0, 135)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel(f"% das {PARAMS['bootstrap_reps']} reamostragens em que o hospital ficou no top {k}")
    ax.set_title(f"Estabilidade do ranking: verde ≥ 80%, amarelo 50–79%, vermelho < 50%", loc="left",
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_estabilidade.png", dpi=150)
    plt.close("all")



def dados_dashboard(df: pd.DataFrame, h: pd.DataFrame, meta: dict | None, bruto_n: int) -> None:
    """Arquivos extras lidos pelo dashboard (dashboard/app.py). Nao mudam nenhum calculo."""
    h.round(4).to_csv(SAIDA / "indicadores_hospitais.csv")
    hp = df.groupby(["CNES", "chave_ref", "nivel_ref"]).agg(
        n_aih=("PROC_REA", "size"), procedimentos=("PROC_REA", lambda s: ", ".join(sorted(s.unique())[:5])),
        obs_valor=("VAL_TOT", "sum"), obs_valor_aj=("valor_aj", "sum"), esp_valor=("esp_valor", "sum"),
        obs_dias_aj=("dias_aj", "sum"), esp_dias=("esp_dias", "sum"),
        obs_obitos=("MORTE", "sum"), esp_obitos=("esp_obitos", "sum"),
    ).reset_index()
    hp["excesso_valor"] = hp["obs_valor_aj"] - hp["esp_valor"]
    hp["excesso_dias"] = hp["obs_dias_aj"] - hp["esp_dias"]
    hp["excesso_obitos"] = hp["obs_obitos"] - hp["esp_obitos"]
    hp.round(3).to_csv(SAIDA / "hospital_procedimento.csv", index=False)
    info = {
        "gerado_em": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "fonte": "SIH/SUS - AIH reduzida (grupo RD), DATASUS, via PySUS",
        "registros_brutos": int(bruto_n),
        "aihs_analisadas": int(len(df)),
        "hospitais": int(len(h)),
        "params": {k: v for k, v in PARAMS.items()},
    }
    info.update(meta or {})
    (SAIDA / "metadados.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

# =============================================================================
# EXECUCAO
# =============================================================================
def executar(bruto: pd.DataFrame, meta: dict | None = None) -> pd.DataFrame:
    t0 = time.perf_counter()
    SAIDA.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    m, k = PARAMS["min_aih_hospital"], PARAMS["ks"][1]

    print("\n=== 2. LIMPEZA ===")
    diag = diagnosticar(bruto)
    diag.to_csv(SAIDA / "diagnostico_colunas.csv", index=False)
    print("Diagnostico das colunas (antes dos filtros):")
    print(diag.to_string(index=False))
    df, funil_lista, perda_h, ajustes = limpar(bruto)
    print("\nPadronizacoes e sinalizacoes (nada disso remove AIHs):")
    for nome, n in ajustes.items():
        print(f"  {nome}: {n}")

    print("\n=== 3. TRANSFORMACAO ===")
    df, referencia, sem_ref = esperado_por_aih(df, PARAMS["min_aih_referencia"], PARAMS["winsor_pct"])
    funil_lista.append(("com referencia de esperado (algum nivel SIGTAP)", len(df), f"sem referencia: {sem_ref}"))
    referencia.to_csv(SAIDA / "referencia_procedimentos.csv", index=False)
    print("Nivel usado como referencia do esperado (% das AIHs):")
    print((df["nivel_ref"].value_counts(normalize=True) * 100).round(2).to_string())
    print(f"AIHs acima do p99 do proprio procedimento (mantidas, cortadas so no calculo do excesso): "
          f"{int(df['acima_p99'].sum()):,}")
    df = ajustar_observado(df, PARAMS["corrigir_vies_p99"])
    h = indicadores_hospital(df)
    h = h.join(perda_h, how="left")
    df_loo, dominados = esperado_sem_proprio_hospital(df, PARAMS["min_aih_referencia"])
    h_loo = indicadores_hospital(df_loo)
    h_sem_corr = indicadores_hospital(ajustar_observado(df, False))
    funil_lista.append((f"em hospitais com >= {m} AIHs (entram no ranking)",
                        int(h.loc[h["n_aih"] >= m, "n_aih"].sum()),
                        f"{int((h['n_aih'] < m).sum())} hospitais com menos de {m} AIHs"))
    funil = pd.DataFrame(funil_lista, columns=["etapa", "registros", "detalhe"])
    funil.insert(2, "removidos", (-funil["registros"].diff()).fillna(0).astype(int))
    funil["pct_restante"] = (funil["registros"] / funil["registros"].iloc[0] * 100).round(2)
    print("\nFunil completo:")
    print(funil.to_string(index=False))
    print(f"\n{len(h)} hospitais | {(h['n_aih'] >= m).sum()} com >= {m} AIHs entram no ranking")

    print("\n=== 4. MODELAGEM ===")
    rank = pontuar(h, PARAMS["pesos"], m)
    est = bootstrap_estabilidade(df, rank, PARAMS["pesos"], k, PARAMS["bootstrap_reps"], PARAMS["seed"])
    rank = alertas(rank.join(est))
    base = baseline(h, m)
    ver = verificacoes(h, rank, df, dominados, k)
    print("Verificacoes:")
    print(ver.to_string(index=False))
    cols = ["posicao", "municipio", "n_aih", "razao_valor", "razao_dias", "razao_obitos", "p_obitos",
            "score", "principal_motivo", f"pct_reps_no_top{k}", "alertas"]
    print()
    print(rank[cols].head(20).to_string())
    ordem = ["posicao", "municipio", "score", "pontos_valor", "pontos_dias", "pontos_obitos", "principal_motivo",
             "n_dimensoes_acima_p75", "alertas", f"pct_reps_no_top{k}", "posicao_p05", "posicao_mediana",
             "posicao_p95", "n_aih", "n_proc_distintos", "pct_aih_removidas_limpeza", "n_aih_acima_p99"]
    rank[ordem + [c for c in rank.columns if c not in ordem]].to_csv(SAIDA / "ranking_hospitais.csv")

    print("\n=== 5. RESULTADOS ===")
    av = avaliar(rank, base, PARAMS["ks"])
    print(av.to_string(index=False))
    sens = sensibilidade(h, h_loo, h_sem_corr, k)
    print("\nAnalise de sensibilidade:")
    print(sens.to_string(index=False))
    inj = teste_injecao(df, rank, k=k)
    print(f"\nTeste de resposta (10 hospitais sorteados, +30% em valor, permanencia e obitos, 20 repeticoes):")
    print(inj.drop(columns="repeticao").agg(["mean", "min", "max"]).round(2).T.to_string())
    graficos(rank, base, funil, k)
    dados_dashboard(df, h, meta, len(bruto))
    for nome, t in [("funil_limpeza", funil), ("verificacoes", ver), ("avaliacao_topk", av),
                    ("sensibilidade", sens), ("teste_injecao", inj)]:
        t.to_csv(SAIDA / f"{nome}.csv", index=False)
    print(f"\nTempo de execucao (limpeza -> resultados): {time.perf_counter() - t0:.1f} s")
    print(f"Arquivos em {SAIDA.resolve()}/")
    return rank


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("arquivos", nargs="*", help="parquet/csv do grupo RD")
    ap.add_argument("--pysus", action="store_true", help="baixar direto do DATASUS via PySUS")
    ap.add_argument("--uf", default="MG")
    ap.add_argument("--ano", type=int, default=2024)
    ap.add_argument("--meses", type=int, nargs="+", default=[1])
    a = ap.parse_args()
    print("=== 1. COLETA ===")
    if a.pysus:
        dados = coletar_pysus(a.uf, a.ano, a.meses)
        meta = {"uf": a.uf, "ano": a.ano, "meses": a.meses}
    else:
        dados = coletar_arquivos(a.arquivos)
        meta = {"arquivos": [Path(x).name for x in a.arquivos]}
    print(f"{len(dados):,} registros carregados, colunas: {list(dados.columns)}")
    executar(dados, meta)
