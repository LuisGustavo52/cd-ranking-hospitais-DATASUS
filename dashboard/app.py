"""
Dashboard - Priorizacao de Hospitais para Analise (SIH/SUS)
==========================================================
Le os arquivos gerados por priorizacao_hospitais.py (pasta resultados/) e mostra:
ranking, motivos, detalhe de cada hospital, comparacao com a regra "maior volume",
qualidade dos dados, robustez e metodologia.

Rodar localmente (na raiz do repositorio):
    pip install -r dashboard/requirements.txt
    python priorizacao_hospitais.py --pysus --uf MG --ano 2024 --meses 1   # gera resultados/
    streamlit run dashboard/app.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent
DADOS = RAIZ / "resultados"
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

# mesma funcao de pontuacao do pipeline: o dashboard nao reimplementa a heuristica
from priorizacao_hospitais import (  # noqa: E402
    DIMENSOES, PARAMS, _metricas_topk, alertas, baseline, jaccard, pontuar,
)

st.set_page_config(page_title="Priorização de Hospitais - SIH/SUS", page_icon="🏥", layout="wide")

NOME_DIM = {"valor": "Valor (R$)", "dias": "Permanência (dias)", "obitos": "Óbitos"}
COR_DIM = {"Valor (R$)": "#3b82f6", "Permanência (dias)": "#22c55e", "Óbitos": "#ef4444"}
MOTIVOS = ["excesso de valor", "excesso de dias", "excesso de obitos"]
PADRAO = {"valor": 1.0, "dias": 1.0, "obitos": 1.0}


def _versao() -> tuple:
    try:
        return tuple(int(x) for x in st.__version__.split(".")[:2])
    except ValueError:
        return (0, 0)


LARGO = {"width": "stretch"} if _versao() >= (1, 50) else {"use_container_width": True}


def br(x: float, casas: int = 0) -> str:
    """Numero no formato brasileiro: 1.234,56"""
    if pd.isna(x):
        return "-"
    return f"{x:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def grafico(fig, altura: int | None = None) -> None:
    if altura:
        fig.update_layout(height=altura)
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, **LARGO)


def tabela(df: pd.DataFrame, **kw) -> None:
    st.dataframe(df, **LARGO, **kw)


# =============================================================================
# DADOS
# =============================================================================
@st.cache_data(show_spinner="Carregando resultados...")
def carregar():
    if not (DADOS / "indicadores_hospitais.csv").exists():
        return None
    tipos = {"CNES": str, "municipio": str}
    h = pd.read_csv(DADOS / "indicadores_hospitais.csv", dtype=tipos).set_index("CNES")
    rank_padrao = pd.read_csv(DADOS / "ranking_hospitais.csv", dtype=tipos).set_index("CNES")
    hp = pd.read_csv(DADOS / "hospital_procedimento.csv", dtype={"CNES": str, "chave_ref": str})
    extras = {}
    for nome in ["funil_limpeza", "verificacoes", "avaliacao_topk", "sensibilidade", "teste_injecao",
                 "diagnostico_colunas"]:
        arq = DADOS / f"{nome}.csv"
        extras[nome] = pd.read_csv(arq) if arq.exists() else pd.DataFrame()
    arq = DADOS / "metadados.json"
    meta = json.loads(arq.read_text(encoding="utf-8")) if arq.exists() else {}
    return h, rank_padrao, hp, extras, meta


def _baixar_json(url: str):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0 (dashboard academico IFSULDEMINAS)"})
    with urlopen(req, timeout=8) as resp:
        return json.load(resp)


@st.cache_data(ttl=86400, show_spinner=False)
def _municipios_ibge(uf: str) -> dict:
    lista = _baixar_json(f"https://servicodados.ibge.gov.br/api/v1/localidades/estados/{uf}/municipios")
    return {str(m["id"])[:6]: m["nome"] for m in lista}


def nomes_municipios(uf: str) -> dict:
    """Integracao com a API de localidades do IBGE (codigo de 6 digitos -> nome).
    Se a API falhar, mostra o codigo; a falha nao fica guardada no cache."""
    try:
        return _municipios_ibge(uf)
    except Exception:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def _hospital_cnes(cnes: str) -> str:
    d = _baixar_json(f"https://apidadosabertos.saude.gov.br/cnes/estabelecimentos/{cnes}")
    return str(d.get("nome_fantasia") or d.get("nome_razao_social") or "").strip().title()


def nome_hospital(cnes: str) -> str:
    """Integracao com a API de dados abertos do Ministerio da Saude (CNES)."""
    try:
        return _hospital_cnes(cnes)
    except Exception:
        return ""


@st.cache_data(show_spinner=False)
def calcular(pesos: tuple, min_aih: int) -> pd.DataFrame:
    """Recalcula o ranking com a MESMA funcao do pipeline (pontuar)."""
    h, rank_padrao, *_ = carregar()
    r = pontuar(h, dict(zip(DIMENSOES, pesos)), min_aih)
    est = [c for c in rank_padrao.columns if c.startswith("pct_reps_no_top") or c.startswith("posicao_p")
           or c == "posicao_mediana"]
    r = r.join(rank_padrao[est], how="left")
    return alertas(r)


@st.cache_data(show_spinner=False)
def curva_k(pesos: tuple, min_aih: int, kmax: int = 100) -> pd.DataFrame:
    h = carregar()[0]
    r = pontuar(h, dict(zip(DIMENSOES, pesos)), min_aih)
    b = baseline(h, min_aih)
    linhas = []
    for k in range(1, min(kmax, len(r)) + 1):
        for nome, x in [("Heurística", r), ("Maior volume", b)]:
            linhas.append({"K": k, "Método": nome, **_metricas_topk(x.head(k), r)})
    return pd.DataFrame(linhas)


carregado = carregar()
if carregado is None:
    st.error("Não encontrei a pasta `resultados/` com os arquivos do pipeline.")
    st.markdown("Rode primeiro, na raiz do repositório:\n\n"
                "```bash\npython priorizacao_hospitais.py --pysus --uf MG --ano 2024 --meses 1\n```")
    st.stop()
h, rank_padrao, hp, extras, meta = carregado
uf = meta.get("uf", "MG")

# =============================================================================
# BARRA LATERAL
# =============================================================================
st.sidebar.header("Configurações", divider="violet")

with st.sidebar.expander("**Pontuação**", icon=":material/tune:"):
    with st.form("form_pontuacao", clear_on_submit=False):
        st.caption("Padrão do trabalho: pesos iguais (1 : 1 : 1) e mínimo de 30 AIHs.")
        w_valor = st.slider("Peso do excesso de valor", 0.0, 3.0, 1.0, 0.5)
        w_dias = st.slider("Peso do excesso de permanência", 0.0, 3.0, 1.0, 0.5)
        w_obitos = st.slider("Peso do excesso de óbitos", 0.0, 3.0, 1.0, 0.5)
        min_aih = st.slider("Mínimo de AIHs por hospital", 30, 300, PARAMS["min_aih_hospital"], 10)
        st.form_submit_button("Recalcular")

pesos = (w_valor, w_dias, w_obitos)
if sum(pesos) == 0:
    st.sidebar.warning("Todos os pesos estão em zero: usando o padrão.")
    pesos = tuple(PADRAO.values())
padrao = pesos == tuple(PADRAO.values()) and min_aih == PARAMS["min_aih_hospital"]
rank = calcular(pesos, min_aih)

with st.sidebar.expander("**Filtros**", icon=":material/filter_alt:", expanded=True):
    usar_ibge = st.checkbox("Nomes dos municípios (API do IBGE)", value=True)
    nomes = nomes_municipios(uf) if usar_ibge else {}
    rank["municipio_nome"] = rank["municipio"].map(nomes).fillna(rank["municipio"])
    k = st.select_slider("Tamanho da lista priorizada (K)", options=[10, 20, 30, 50, 100], value=20)
    mun_sel = st.multiselect("Município", sorted(rank["municipio_nome"].unique()), placeholder="Todos")
    mot_sel = st.multiselect("Motivo principal", MOTIVOS, default=MOTIVOS)
    so_sig = st.checkbox("Só hospitais com excesso de óbitos significativo")
    so_estavel = st.checkbox("Só hospitais estáveis (≥ 50% no bootstrap)", disabled=not padrao,
                             help="A estabilidade foi calculada com os pesos padrão.")
    faixa = st.slider("Nº de AIHs do hospital", int(rank["n_aih"].min()), int(rank["n_aih"].max()),
                      (int(rank["n_aih"].min()), int(rank["n_aih"].max())))

with st.sidebar.expander("**Detalhar hospital**", icon=":material/local_hospital:", expanded=True):
    rotulo = {c: f"{int(x['posicao'])}º · {c} · {x['municipio_nome']}" for c, x in rank.iterrows()}
    hosp_sel = st.selectbox("Hospital (posição · CNES · município)", list(rotulo), format_func=rotulo.get)
    usar_cnes = st.checkbox("Buscar nome do hospital (API CNES)", value=True)

col_est = next((c for c in rank.columns if c.startswith("pct_reps_no_top")), None)
filtro = rank["principal_motivo"].isin(mot_sel)
filtro &= rank["n_aih"].between(*faixa)
if mun_sel:
    filtro &= rank["municipio_nome"].isin(mun_sel)
if so_sig:
    filtro &= rank["obitos_significativo"]
if so_estavel and col_est:
    filtro &= rank[col_est] >= 50
visivel = rank[filtro]
top = visivel.head(k)

# =============================================================================
# AREA PRINCIPAL
# =============================================================================
st.header("Priorização de Hospitais para Análise · SIH/SUS", divider="violet")
periodo = (f"{uf}, competência(s) {', '.join(f'{m:02d}' for m in meta['meses'])}/{meta['ano']}"
           if "meses" in meta else ", ".join(meta.get("arquivos", [])))
st.caption(f"Fonte: {meta.get('fonte', 'SIH/SUS (DATASUS)')} · {periodo} · resultados gerados em "
           f"{meta.get('gerado_em', '-')}. O ranking indica por onde começar a análise: não aponta "
           "irregularidade nem mede qualidade assistencial.")
if not padrao:
    st.info(f"Pontuação recalculada com pesos {br(pesos[0], 1)} : {br(pesos[1], 1)} : {br(pesos[2], 1)} e "
            f"mínimo de {min_aih} AIHs. A estabilidade (bootstrap) continua sendo a dos pesos padrão.",
            )

# KPIs
base = baseline(h, min_aih)
m_heur = _metricas_topk(rank.head(k), rank)
m_base = _metricas_topk(base.head(k), rank)
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Hospitais no ranking", br(len(rank)), help=f"Com pelo menos {min_aih} AIHs no período")
c2.metric("AIHs analisadas", br(rank["n_aih"].sum()))
c3.metric("Valor pago (R$ milhões)", br(rank["obs_valor"].sum() / 1e6, 1))
c4.metric(f"Valor dos top {k}: obs. ÷ esperado", br(m_heur["razao_OE_valor_selecionados"], 2),
          delta=f"{br(m_heur['razao_OE_valor_selecionados'] - m_base['razao_OE_valor_selecionados'], 2)} vs. maior volume",
          delta_color="off", help="1,00 = igual à média de MG para os mesmos procedimentos")
c5.metric(f"Óbitos dos top {k}: obs. ÷ esperado", br(m_heur["razao_OE_obitos_selecionados"], 2),
          delta=f"{br(m_heur['razao_OE_obitos_selecionados'] - m_base['razao_OE_obitos_selecionados'], 2)} vs. maior volume",
          delta_color="off")

abas = st.tabs(["Ranking", "Por que foram priorizados", "Hospital", "Heurística × maior volume",
                "Qualidade dos dados", "Robustez", "Metodologia"])

# ---------------------------------------------------------------- Ranking
with abas[0]:
    st.subheader(f"Top {k} hospitais priorizados", divider="gray")
    if top.empty:
        st.warning("Nenhum hospital atende aos filtros escolhidos.")
    else:
        st.caption(f"{len(visivel)} de {len(rank)} hospitais atendem aos filtros. A posição é a do ranking geral.")
        longo = top.reset_index().melt(
            id_vars=["CNES", "posicao", "municipio_nome", "score", "n_aih"],
            value_vars=[f"pontos_{d}" for d in DIMENSOES], var_name="dim", value_name="pontos")
        longo["Dimensão"] = longo["dim"].str.replace("pontos_", "").map(NOME_DIM)
        longo["Hospital"] = longo["posicao"].astype(int).astype(str) + "º · " + longo["CNES"] + " · " + longo["municipio_nome"]
        ordem = list(dict.fromkeys(longo.sort_values("posicao")["Hospital"]))
        fig = px.bar(longo, x="pontos", y="Hospital", color="Dimensão", orientation="h",
                     color_discrete_map=COR_DIM, hover_data={"score": ":.1f", "n_aih": True, "dim": False},
                     labels={"pontos": "Pontos no score (máx. 33,3 por dimensão)"},
                     title="Score de cada hospital, dividido pelo que o levou ao topo")
        fig.update_yaxes(categoryorder="array", categoryarray=ordem[::-1], title=None)
        fig.update_layout(legend=dict(orientation="h", y=1.08, x=0), xaxis_range=[0, 100])
        grafico(fig, altura=max(380, 26 * len(top) + 120))

    st.subheader("Tabela do ranking", divider="gray")
    colunas = ["posicao", "municipio_nome", "n_aih", "score", "principal_motivo", "razao_valor", "razao_dias",
               "razao_obitos", "excesso_valor", "excesso_dias", "excesso_obitos", "p_obitos", "alertas"]
    if col_est:
        colunas.insert(5, col_est)
    config = {
               "posicao": st.column_config.NumberColumn("Posição", format="%dº"),
               "municipio_nome": "Município",
               "n_aih": st.column_config.NumberColumn("AIHs"),
               "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=100, format="%.1f"),
               "principal_motivo": "Motivo principal",
               "razao_valor": st.column_config.NumberColumn("Valor O÷E", format="%.2f"),
               "razao_dias": st.column_config.NumberColumn("Dias O÷E", format="%.2f"),
               "razao_obitos": st.column_config.NumberColumn("Óbitos O÷E", format="%.2f"),
               "excesso_valor": st.column_config.NumberColumn("Excesso R$", format="%.0f"),
               "excesso_dias": st.column_config.NumberColumn("Excesso dias", format="%.0f"),
               "excesso_obitos": st.column_config.NumberColumn("Excesso óbitos", format="%.1f"),
               "p_obitos": st.column_config.NumberColumn("p (óbitos)", format="%.3f"),
               "alertas": "Alertas",
    }
    if col_est:
        config[col_est] = st.column_config.NumberColumn("Estável no top 20 (%)", format="%.0f%%")
    so_top = st.toggle("Mostrar só o top K", value=True)
    tabela(visivel[colunas].head(k if so_top else len(visivel)), column_config=config)
    st.download_button("Baixar ranking (CSV)", visivel.to_csv().encode("utf-8"), "ranking_filtrado.csv",
                       "text/csv")

# ---------------------------------------------------------------- Por que
with abas[1]:
    st.subheader("Observado ÷ esperado de cada hospital", divider="gray")
    st.caption("Cada ponto é um hospital. 1,00 = igual à média de MG para os mesmos procedimentos. "
               "Tamanho = nº de AIHs.")
    opcoes = {"Valor": "razao_valor", "Permanência": "razao_dias", "Óbitos": "razao_obitos"}
    ca, cb = st.columns(2)
    eixo_x = ca.radio("Eixo horizontal", list(opcoes), index=0, horizontal=True)
    eixo_y = cb.radio("Eixo vertical", list(opcoes), index=2, horizontal=True)
    disp = visivel.reset_index().copy()
    disp["Grupo"] = np.where(disp["CNES"].isin(top.index), f"Top {k}", "Demais")
    fig = px.scatter(disp, x=opcoes[eixo_x], y=opcoes[eixo_y], size="n_aih", color="Grupo",
                     color_discrete_map={f"Top {k}": "#f59e0b", "Demais": "#64748b"},
                     hover_name="CNES", size_max=40,
                     hover_data={"posicao": True, "municipio_nome": True, "score": ":.1f", "n_aih": True,
                                 "principal_motivo": True, "Grupo": False},
                     labels={opcoes[eixo_x]: f"{eixo_x}: obs. ÷ esperado", opcoes[eixo_y]: f"{eixo_y}: obs. ÷ esperado"})
    fig.add_hline(y=1, line_dash="dash", line_color="#94a3b8")
    fig.add_vline(x=1, line_dash="dash", line_color="#94a3b8")
    grafico(fig, altura=560)

    cc, cd = st.columns(2)
    with cc:
        cont = top["principal_motivo"].value_counts().reindex(MOTIVOS, fill_value=0).reset_index()
        cont.columns = ["Motivo", "Hospitais"]
        grafico(px.bar(cont, x="Motivo", y="Hospitais", color="Motivo", title=f"Motivo principal no top {k}",
                       color_discrete_sequence=list(COR_DIM.values())).update_layout(showlegend=False), 360)
    with cd:
        grafico(px.histogram(visivel, x="score", nbins=25, title="Distribuição do score",
                             labels={"score": "Score (0–100)"}, color_discrete_sequence=["#8b5cf6"]), 360)

# ---------------------------------------------------------------- Hospital
with abas[2]:
    x = rank.loc[hosp_sel]
    nome = nome_hospital(hosp_sel) if usar_cnes else ""
    st.subheader(f"{nome or 'CNES ' + hosp_sel} · {x['municipio_nome']}", divider="gray")
    st.caption(f"CNES {hosp_sel} · município {x['municipio']} · {int(x['n_proc_distintos'])} procedimentos "
               f"distintos · {int(x['n_aih_acima_p99'])} AIHs acima do p99 do próprio procedimento")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Posição", f"{int(x['posicao'])}º de {len(rank)}")
    m2.metric("Score", br(x["score"], 1))
    m3.metric("AIHs", br(x["n_aih"]))
    if col_est and pd.notna(x.get(col_est)):
        m4.metric("Estável no top 20", f"{br(x[col_est])}%",
                  help=f"Posição entre {int(x['posicao_p05'])}º e {int(x['posicao_p95'])}º em 90% das reamostragens")
    if x["alertas"]:
        st.warning(f"Alertas: {x['alertas']}")

    st.markdown("**Observado × esperado em cada dimensão**")
    cols = st.columns(3)
    unidades = {"valor": ("R$", 0), "dias": ("dias", 0), "obitos": ("óbitos", 1)}
    for col, d in zip(cols, DIMENSOES):
        obs = x["obs_obitos"] if d == "obitos" else x[f"obs_{d}_aj"]
        dd = pd.DataFrame({"Medida": ["Observado", "Esperado"], "v": [obs, x[f"esp_{d}"]]})
        f = px.bar(dd, x="Medida", y="v", color="Medida", color_discrete_sequence=["#f59e0b", "#64748b"],
                   title=f"{NOME_DIM[d]} · O÷E {br(x[f'razao_{d}'], 2)}", labels={"v": unidades[d][0], "Medida": ""})
        f.update_layout(showlegend=False)
        with col:
            grafico(f, 300)
            st.caption(f"Excesso: {br(x[f'excesso_{d}'], unidades[d][1])} {unidades[d][0]} · "
                       f"{br(x[f'pontos_{d}'], 1)} pontos" + (f" · p = {br(x['p_obitos'], 3)}" if d == "obitos" else ""))

    st.markdown("**Procedimentos que mais pesam no excesso (drill-down)**")
    dim_proc = st.radio("Dimensão", ["valor", "dias", "obitos"], format_func=NOME_DIM.get, horizontal=True)
    proc = hp[hp["CNES"] == hosp_sel].sort_values(f"excesso_{dim_proc}", ascending=False).head(10)
    if proc.empty:
        st.info("Sem detalhamento por procedimento para este hospital.")
    else:
        proc = proc.assign(Procedimento=proc["chave_ref"] + " (" + proc["nivel_ref"] + ")")
        f = px.bar(proc, x=f"excesso_{dim_proc}", y="Procedimento", orientation="h",
                   hover_data={"n_aih": True, "procedimentos": True},
                   labels={f"excesso_{dim_proc}": f"Excesso ({unidades[dim_proc][0]})"},
                   color_discrete_sequence=[COR_DIM[NOME_DIM[dim_proc]]])
        f.update_yaxes(categoryorder="total ascending", title=None)
        grafico(f, 380)
        st.caption("Código SIGTAP do procedimento (ou do nível usado como referência). "
                   "Consulte o nome em sigtap.datasus.gov.br.")

# ---------------------------------------------------------------- Heuristica x volume
with abas[3]:
    st.subheader("Heurística × regra de referência (maior volume)", divider="gray")
    st.caption("Com o mesmo número K de hospitais: a regra por volume cobre mais internações; "
               "a heurística escolhe hospitais mais acima do esperado.")
    curva = curva_k(pesos, min_aih)
    metricas = {
        "Óbitos dos selecionados: obs. ÷ esperado": "razao_OE_obitos_selecionados",
        "Valor dos selecionados: obs. ÷ esperado": "razao_OE_valor_selecionados",
        "Permanência dos selecionados: obs. ÷ esperado": "razao_OE_dias_selecionados",
        "Excesso de valor capturado (%)": "excesso_valor_capturado_pct",
        "Excesso de óbitos capturado (%)": "excesso_obitos_capturado_pct",
        "Cobertura de internações (%)": "cobertura_aih_pct",
        "Cobertura de valor (%)": "cobertura_valor_pct",
    }
    escolha = st.selectbox("Métrica", list(metricas))
    f = px.line(curva, x="K", y=metricas[escolha], color="Método",
                color_discrete_map={"Heurística": "#8b5cf6", "Maior volume": "#94a3b8"},
                labels={metricas[escolha]: escolha, "K": "K hospitais selecionados"})
    if "obs. ÷" in escolha:
        f.add_hline(y=1, line_dash="dash", line_color="#94a3b8")
    f.add_vline(x=k, line_dash="dot", line_color="#f59e0b")
    grafico(f, 420)
    tab_k = pd.DataFrame({"Heurística": _metricas_topk(rank.head(k), rank),
                          "Maior volume": _metricas_topk(base.head(k), rank)})
    tab_k.index = [{v: kk for kk, v in metricas.items()}.get(i, i) for i in tab_k.index]
    st.markdown(f"**Comparação com K = {k}** · hospitais em comum (Jaccard): "
                f"{br(jaccard(rank.head(k).index, base.head(k).index), 2)}")
    tabela(tab_k.round(3))

# ---------------------------------------------------------------- Qualidade
with abas[4]:
    st.subheader("Funil de limpeza", divider="gray")
    fun = extras["funil_limpeza"]
    if not fun.empty:
        ini, fim = fun["registros"].iloc[0], fun["registros"].iloc[-1]
        st.caption(f"De {br(ini)} AIHs brutas, {br(fim)} ({br(fim / ini * 100, 1)}%) chegam ao ranking.")
        ff_ = fun.iloc[1:].copy()
        f = px.bar(ff_, x="removidos", y="etapa", orientation="h", hover_data={"detalhe": True},
                   labels={"removidos": "AIHs removidas", "etapa": ""}, color_discrete_sequence=["#ef4444"])
        f.update_yaxes(categoryorder="array", categoryarray=list(ff_["etapa"])[::-1])
        grafico(f, 420)
        tabela(fun)
    st.subheader("Verificações automáticas", divider="gray")
    ver = extras["verificacoes"]
    if not ver.empty:
        ver = ver.assign(status=np.where(ver["ok"], "✅", "⚠️"))[["status", "verificacao", "valor", "como_ler"]]
        tabela(ver, hide_index=True)
    st.subheader("Diagnóstico das colunas (antes dos filtros)", divider="gray")
    tabela(extras["diagnostico_colunas"], hide_index=True)

# ---------------------------------------------------------------- Robustez
with abas[5]:
    st.subheader("Estabilidade do ranking (bootstrap)", divider="gray")
    if col_est:
        est = rank_padrao.head(30).reset_index()
        est["Hospital"] = est["posicao"].astype(str) + "º · " + est["CNES"]
        est["Faixa"] = pd.cut(est[col_est], [-1, 49.9, 79.9, 101], labels=["< 50%", "50–79%", "≥ 80%"])
        f = px.bar(est, x=col_est, y="Hospital", orientation="h", color="Faixa",
                   color_discrete_map={"≥ 80%": "#22c55e", "50–79%": "#f59e0b", "< 50%": "#ef4444"},
                   hover_data={"posicao_p05": True, "posicao_p95": True},
                   labels={col_est: f"% das {PARAMS['bootstrap_reps']} reamostragens no top 20"})
        f.update_yaxes(categoryorder="array", categoryarray=list(est["Hospital"])[::-1], title=None)
        f.add_vline(x=50, line_dash="dash", line_color="#94a3b8")
        grafico(f, 640)
        st.caption("Pesos padrão. As AIHs são reamostradas e o score recalculado; "
                   "verde = o hospital fica no top 20 em pelo menos 80% das vezes.")
    st.subheader("Análise de sensibilidade", divider="gray")
    sens = extras["sensibilidade"]
    if not sens.empty:
        cj = [c for c in sens.columns if c.startswith("jaccard_top") and c.endswith("vs_padrao")][0]
        f = px.bar(sens, x=cj, y="cenario", orientation="h", range_x=[0, 1],
                   labels={cj: "Hospitais em comum com o top 20 padrão (Jaccard)", "cenario": ""},
                   color_discrete_sequence=["#8b5cf6"])
        f.update_yaxes(categoryorder="array", categoryarray=list(sens["cenario"])[::-1])
        grafico(f, 420)
        tabela(sens, hide_index=True)
    st.subheader("Teste de resposta (+30% em valor, permanência e óbitos)", divider="gray")
    inj = extras["teste_injecao"]
    if not inj.empty:
        tabela(inj.drop(columns="repeticao").agg(["mean", "min", "max"]).T.round(2)
               .rename(columns={"mean": "média", "min": "mínimo", "max": "máximo"}))
        st.caption("10 hospitais sorteados por repetição, 20 repetições. Mostra se a lista responde aos critérios.")

# ---------------------------------------------------------------- Metodologia
with abas[6]:
    st.subheader("Como o score é calculado", divider="gray")
    st.markdown(
        "1. **Esperado de cada AIH:** média de MG do seu procedimento (`PROC_REA`), com valores cortados no p99. "
        "Procedimento com menos de 30 AIHs no estado usa o nível de cima da tabela SIGTAP.\n"
        "2. **Por hospital (`CNES`):** soma do observado (O) e do esperado (E) em valor (`VAL_TOT`), "
        "permanência (`DIAS_PERM`) e óbitos (`MORTE`). O observado é cortado no mesmo p99.\n"
        "3. **Excesso** = O − E em cada dimensão.\n"
        "4. **Score** = média ponderada dos percentis do excesso, de 0 a 100. Só entram hospitais com 30 ou mais AIHs.")
    st.latex(r"\text{Score}_h = 100 \times \sum_{d} w_d \cdot \text{percentil}\left(O_{h,d} - E_{h,d}\right)")
    st.markdown("**Regra de referência:** os K hospitais com mais internações.  \n"
                "**Limitação:** o ranking prioriza a análise; não comprova irregularidade nem mede qualidade.")
    st.subheader("Colunas do SIH/SUS usadas", divider="gray")
    st.markdown(
        "- `CNES`: código do hospital\n- `PROC_REA`: procedimento realizado (SIGTAP)\n"
        "- `VAL_TOT`: valor pago pela AIH (R$)\n- `DIAS_PERM`: dias de permanência\n"
        "- `MORTE`: óbito na internação (1 sim, 0 não)\n"
        "- `IDENT`, `N_AIH`: limpeza (AIH principal, sem duplicata)\n- `MUNIC_MOV`: município do hospital")
    with st.expander("Parâmetros usados no pipeline"):
        st.json(meta.get("params", PARAMS))
