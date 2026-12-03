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

Colunas usadas pela heuristica (5): CNES, PROC_REA, VAL_TOT, DIAS_PERM, MORTE
Colunas usadas so na limpeza/relatorio (3): N_AIH, IDENT, MUNIC_MOV

Etapas: COLETA -> LIMPEZA -> TRANSFORMACAO -> MODELAGEM -> RESULTADOS

Uso
---
  python priorizacao_hospitais.py --pysus --uf MG --ano 2024 --meses 1 2 3
  python priorizacao_hospitais.py arquivo1.parquet [arquivo2.parquet ...]
  # ou, no seu codigo, com o DataFrame que o PySUS ja retornou:
  from priorizacao_hospitais import executar
  executar(df)

Saidas em resultados/: funil_limpeza.csv, ranking_hospitais.csv, avaliacao_topk.csv,
sensibilidade.csv, teste_injecao.csv, grafico_cobertura.png, grafico_top20.png
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

COLUNAS = ["N_AIH", "IDENT", "CNES", "MUNIC_MOV", "PROC_REA", "DIAS_PERM", "VAL_TOT", "MORTE"]
DIMENSOES = ["valor", "dias", "obitos"]

PARAMS = {
    "min_aih_hospital": 30,   # hospital so entra no ranking com >= 30 AIHs no periodo
    "min_aih_referencia": 30, # media de um procedimento so vale com >= 30 AIHs no estado
    "winsor_pct": 0.99,       # corta extremos de DIAS_PERM/VAL_TOT (p99 do procedimento) no calculo do esperado
    "pesos": {"valor": 1 / 3, "dias": 1 / 3, "obitos": 1 / 3},
    "ks": [10, 20, 50],
}
SAIDA = Path("resultados")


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
def limpar(bruto: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = bruto[[c for c in COLUNAS if c in bruto]].copy()
    for c in df.columns:
        df[c] = df[c].astype("string").str.strip().fillna("")
    funil = [("registros brutos", len(df))]

    def passo(nome, mascara):
        nonlocal df
        df = df[mascara]
        funil.append((nome, len(df)))

    passo("so AIH principal (IDENT = 1)", df["IDENT"] == "1")
    passo("sem N_AIH duplicado", ~df["N_AIH"].duplicated(keep="first"))
    passo("CNES preenchido (7 digitos)", df["CNES"].str.fullmatch(r"\d{7}"))
    passo("PROC_REA valido (10 digitos)", df["PROC_REA"].str.fullmatch(r"\d{10}"))

    df["DIAS_PERM"] = pd.to_numeric(df["DIAS_PERM"], errors="coerce").astype("float64")
    df["VAL_TOT"] = pd.to_numeric(df["VAL_TOT"], errors="coerce").astype("float64")
    df["MORTE"] = pd.to_numeric(df["MORTE"], errors="coerce").astype("float64")
    passo("DIAS_PERM numerico e >= 0", df["DIAS_PERM"] >= 0)
    passo("VAL_TOT numerico e > 0", df["VAL_TOT"] > 0)
    passo("MORTE em {0, 1}", df["MORTE"].isin([0, 1]))

    funil = pd.DataFrame(funil, columns=["etapa", "registros"])
    funil["removidos"] = (-funil["registros"].diff()).fillna(0).astype(int)
    funil["pct_restante"] = (funil["registros"] / funil["registros"].iloc[0] * 100).round(2)
    return df.reset_index(drop=True), funil


# =============================================================================
# 3. TRANSFORMACAO  (AIH -> valor esperado -> indicadores por hospital)
# =============================================================================
def _referencia(df: pd.DataFrame, chave: str, min_n: int, p: float) -> pd.DataFrame:
    g = df.groupby(chave)
    lim_d = g["DIAS_PERM"].transform(lambda s: s.quantile(p))
    lim_v = g["VAL_TOT"].transform(lambda s: s.quantile(p))
    tmp = df.assign(d=df["DIAS_PERM"].clip(upper=lim_d), v=df["VAL_TOT"].clip(upper=lim_v))
    ref = tmp.groupby(chave).agg(n=("d", "size"), esp_dias=("d", "mean"),
                                 esp_valor=("v", "mean"), esp_obitos=("MORTE", "mean"))
    return ref[ref["n"] >= min_n]


def esperado_por_aih(df: pd.DataFrame, min_n: int, p: float) -> pd.DataFrame:
    """Esperado de cada AIH = media estadual do seu procedimento. Se o procedimento
    tiver poucas AIHs, sobe na hierarquia SIGTAP: forma de organizacao (6 dig.),
    subgrupo (4 dig.), grupo (2 dig.). Continua usando so a coluna PROC_REA."""
    df = df.copy()
    for col in ["esp_dias", "esp_valor", "esp_obitos"]:
        df[col] = np.nan
    df["nivel_ref"] = ""
    for nome, k in [("procedimento", 10), ("forma_org", 6), ("subgrupo", 4), ("grupo", 2)]:
        df["_chave"] = df["PROC_REA"].str[:k]
        ref = _referencia(df, "_chave", min_n, p)
        falta = df["esp_dias"].isna() & df["_chave"].isin(ref.index)
        for col in ["esp_dias", "esp_valor", "esp_obitos"]:
            df.loc[falta, col] = df.loc[falta, "_chave"].map(ref[col])
        df.loc[falta, "nivel_ref"] = nome
    return df.drop(columns="_chave").dropna(subset=["esp_dias"])


def indicadores_hospital(df: pd.DataFrame) -> pd.DataFrame:
    h = df.groupby("CNES").agg(
        municipio=("MUNIC_MOV", "first"),
        n_aih=("PROC_REA", "size"),
        n_proc_distintos=("PROC_REA", "nunique"),
        obs_valor=("VAL_TOT", "sum"), esp_valor=("esp_valor", "sum"),
        obs_dias=("DIAS_PERM", "sum"), esp_dias=("esp_dias", "sum"),
        obs_obitos=("MORTE", "sum"), esp_obitos=("esp_obitos", "sum"),
    )
    for d in DIMENSOES:
        h[f"razao_{d}"] = (h[f"obs_{d}"] / h[f"esp_{d}"]).round(3)       # O/E  (1 = dentro do esperado)
        h[f"excesso_{d}"] = (h[f"obs_{d}"] - h[f"esp_{d}"]).round(2)     # O-E  (em R$, dias, obitos)
    h["perm_media"] = (h["obs_dias"] / h["n_aih"]).round(2)
    h["valor_medio"] = (h["obs_valor"] / h["n_aih"]).round(2)
    return h


# =============================================================================
# 4. MODELAGEM  (funcao de pontuacao)
# =============================================================================
def pontuar(h: pd.DataFrame, pesos: dict, min_aih: int) -> pd.DataFrame:
    """score = soma_d  peso_d * percentil(excesso_d)   , com score em [0, 100]."""
    r = h[h["n_aih"] >= min_aih].copy()
    total = sum(pesos.values())
    r["score"] = 0.0
    for d in DIMENSOES:
        r[f"pct_{d}"] = r[f"excesso_{d}"].rank(pct=True)
        r["score"] += pesos[d] / total * r[f"pct_{d}"]
    r["score"] = (r["score"] * 100).round(2)
    r["principal_motivo"] = r[[f"pct_{d}" for d in DIMENSOES]].idxmax(axis=1).str.replace("pct_", "excesso de ")
    r = r.sort_values(["score", "n_aih"], ascending=False)
    r["posicao"] = np.arange(1, len(r) + 1)
    return r


def baseline(h: pd.DataFrame, min_aih: int) -> pd.DataFrame:
    r = h[h["n_aih"] >= min_aih].sort_values("n_aih", ascending=False).copy()
    r["posicao"] = np.arange(1, len(r) + 1)
    return r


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
    return {k: round(v, 2) for k, v in m.items()}


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return round(len(a & b) / len(a | b), 3) if a | b else 1.0


def avaliar(rank: pd.DataFrame, base: pd.DataFrame, ks: list[int]) -> pd.DataFrame:
    linhas = []
    for k in ks:
        for nome, r in [("heuristica", rank), ("baseline_volume", base)]:
            linhas.append({"K": k, "metodo": nome, **_metricas_topk(r.head(k), rank)})
        linhas[-1]["jaccard_heuristica_x_baseline"] = jaccard(rank.head(k).index, base.head(k).index)
    return pd.DataFrame(linhas)


def sensibilidade(h: pd.DataFrame, k: int) -> pd.DataFrame:
    ref = pontuar(h, PARAMS["pesos"], PARAMS["min_aih_hospital"])
    cenarios = {
        "pesos iguais (padrao)": ({"valor": 1, "dias": 1, "obitos": 1}, PARAMS["min_aih_hospital"]),
        "foco financeiro 2:1:1": ({"valor": 2, "dias": 1, "obitos": 1}, PARAMS["min_aih_hospital"]),
        "foco permanencia 1:2:1": ({"valor": 1, "dias": 2, "obitos": 1}, PARAMS["min_aih_hospital"]),
        "foco obitos 1:1:2": ({"valor": 1, "dias": 1, "obitos": 2}, PARAMS["min_aih_hospital"]),
        "sem obitos 1:1:0": ({"valor": 1, "dias": 1, "obitos": 0}, PARAMS["min_aih_hospital"]),
        "min 50 AIHs": (PARAMS["pesos"], 50),
        "min 100 AIHs": (PARAMS["pesos"], 100),
    }
    linhas = []
    for nome, (pesos, min_aih) in cenarios.items():
        r = pontuar(h, pesos, min_aih)
        comum = ref.index.intersection(r.index)
        spearman = ref.loc[comum, "posicao"].rank().corr(r.loc[comum, "posicao"].rank())
        linhas.append({"cenario": nome, "hospitais_no_ranking": len(r),
                       f"jaccard_top{k}_vs_padrao": jaccard(ref.head(k).index, r.head(k).index),
                       "spearman_vs_padrao": round(spearman, 3)})
    return pd.DataFrame(linhas)


def teste_injecao(df_esp: pd.DataFrame, k: int = 20, n_hosp: int = 10, fator: float = 1.3,
                  repeticoes: int = 20, seed: int = 0) -> pd.DataFrame:
    """Validacao sem rotulo: escolhe n_hosp hospitais ao acaso, infla VAL_TOT e DIAS_PERM
    das AIHs deles em `fator` (ex.: 1.3 = +30%) e mede quantos aparecem no top-K.
    Uma boa heuristica deve 'achar' os hospitais adulterados; a regra por volume nao."""
    rng = np.random.default_rng(seed)
    elegiveis = df_esp["CNES"].value_counts()
    elegiveis = elegiveis[elegiveis >= PARAMS["min_aih_hospital"]].index.to_numpy()
    linhas = []
    for i in range(repeticoes):
        alvo = set(rng.choice(elegiveis, size=min(n_hosp, len(elegiveis)), replace=False))
        d = df_esp.copy()
        m = d["CNES"].isin(alvo)
        d.loc[m, "VAL_TOT"] *= fator
        d.loc[m, "DIAS_PERM"] = (d.loc[m, "DIAS_PERM"] * fator).round()
        h = indicadores_hospital(d)
        r = pontuar(h, PARAMS["pesos"], PARAMS["min_aih_hospital"])
        b = baseline(h, PARAMS["min_aih_hospital"])
        linhas.append({"repeticao": i + 1,
                       f"heuristica_achou_no_top{k}": len(alvo & set(r.head(k).index)),
                       f"baseline_achou_no_top{k}": len(alvo & set(b.head(k).index))})
    return pd.DataFrame(linhas)


def graficos(rank: pd.DataFrame, base: pd.DataFrame) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib nao instalado: graficos pulados")
        return
    ks = np.arange(1, min(100, len(rank)) + 1)
    fig, eixos = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, met, tit in [(eixos[0], "excesso_valor_capturado_pct", "Excesso de valor capturado (%)"),
                         (eixos[1], "cobertura_aih_pct", "Cobertura de internacoes (%)")]:
        for nome, r, cor in [("Heuristica", rank, "#2563eb"), ("Baseline (volume)", base, "#9ca3af")]:
            ax.plot(ks, [_metricas_topk(r.head(k), rank)[met] for k in ks], label=nome, color=cor, lw=2)
        ax.set_xlabel("K hospitais selecionados")
        ax.set_title(tit)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_cobertura.png", dpi=150)

    top = rank.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.barh(top.index.astype(str), top["score"], color="#2563eb")
    ax.set_xlabel("Score (0-100)")
    ax.set_title("Top 20 hospitais priorizados (CNES)")
    fig.tight_layout()
    fig.savefig(SAIDA / "grafico_top20.png", dpi=150)
    plt.close("all")


# =============================================================================
# EXECUCAO
# =============================================================================
def executar(bruto: pd.DataFrame) -> pd.DataFrame:
    t0 = time.perf_counter()
    SAIDA.mkdir(exist_ok=True)
    pd.set_option("display.width", 170)
    pd.set_option("display.max_columns", 20)

    print("\n=== 2. LIMPEZA ===")
    df, funil = limpar(bruto)
    print(funil.to_string(index=False))

    print("\n=== 3. TRANSFORMACAO ===")
    df = esperado_por_aih(df, PARAMS["min_aih_referencia"], PARAMS["winsor_pct"])
    print("Nivel usado como referencia do esperado (% das AIHs):")
    print((df["nivel_ref"].value_counts(normalize=True) * 100).round(2).to_string())
    h = indicadores_hospital(df)
    print(f"{len(h)} hospitais | {(h['n_aih'] >= PARAMS['min_aih_hospital']).sum()} com >= "
          f"{PARAMS['min_aih_hospital']} AIHs entram no ranking")

    print("\n=== 4. MODELAGEM ===")
    rank = pontuar(h, PARAMS["pesos"], PARAMS["min_aih_hospital"])
    base = baseline(h, PARAMS["min_aih_hospital"])
    cols = ["posicao", "municipio", "n_aih", "razao_valor", "razao_dias", "razao_obitos",
            "excesso_valor", "excesso_dias", "excesso_obitos", "score", "principal_motivo"]
    print(rank[cols].head(20).to_string())
    rank.to_csv(SAIDA / "ranking_hospitais.csv")

    print("\n=== 5. RESULTADOS ===")
    av = avaliar(rank, base, PARAMS["ks"])
    print(av.to_string(index=False))
    sens = sensibilidade(h, PARAMS["ks"][1])
    print("\nAnalise de sensibilidade:")
    print(sens.to_string(index=False))
    inj = teste_injecao(df, k=PARAMS["ks"][1])
    print(f"\nTeste de injecao (10 hospitais sorteados com +30% em valor e permanencia, 20 repeticoes):")
    print(inj.drop(columns="repeticao").agg(["mean", "min", "max"]).round(2).to_string())
    inj.to_csv(SAIDA / "teste_injecao.csv", index=False)
    graficos(rank, base)
    funil.to_csv(SAIDA / "funil_limpeza.csv", index=False)
    av.to_csv(SAIDA / "avaliacao_topk.csv", index=False)
    sens.to_csv(SAIDA / "sensibilidade.csv", index=False)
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
    dados = coletar_pysus(a.uf, a.ano, a.meses) if a.pysus else coletar_arquivos(a.arquivos)
    print(f"{len(dados):,} registros carregados, colunas: {list(dados.columns)}")
    executar(dados)
