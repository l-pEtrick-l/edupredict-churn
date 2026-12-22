import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import CAT_FEATURES, DATE_COL, ID_COL, NUM_FEATURES, TARGET
from src.data import churn_by_segment, univariate_tests
from src.ui import (
    MUTED, PRIMARY, RISK, SAFE, chart, curso_label, get_data, hero, kpi, label, note, num, pct, section,
)

hero("Análise Exploratória", "Qualidade dos dados e fatores associados à evasão.")
df = get_data()
rate = df[TARGET].mean()

note(
    "Base <b>sintética</b> com uma única foto mensal: cada linha é um aluno em "
    f"{df[DATE_COL].dt.strftime('%d/%m/%Y').iloc[0]} e o alvo indica evasão nos 30 dias seguintes. "
    "As relações abaixo são <b>associações</b>; elas não provam que um fator causa a evasão."
)

# ---------------------------- qualidade -------------------------------- #
c = st.columns(5)
kpi(c[0], "Alunos", f"{len(df):,}".replace(",", "."), f"{df[ID_COL].nunique()} IDs únicos")
kpi(c[1], "Colunas", f"{df.shape[1]}", f"{len(NUM_FEATURES) + len(CAT_FEATURES)} usadas como features")
kpi(c[2], "Valores ausentes", f"{int(df.isna().sum().sum())}", "em todas as colunas", SAFE)
kpi(c[3], "Linhas duplicadas", f"{int(df.duplicated().sum())}", "registros repetidos", SAFE)
kpi(c[4], "Taxa de churn", pct(rate), f"{int(df[TARGET].sum())} de {len(df)} · classes desbalanceadas", RISK)

with st.expander("Dicionário de dados e uso no modelo"):
    desc = {
        ID_COL: "Identificador do aluno", DATE_COL: "Data da foto mensal", "curso": "Curso matriculado",
        "meses_matriculado": "Tempo de casa em meses", "frequencia_pct": "Frequência nas aulas (%)",
        "media_notas": "Média das notas (0–10)", "variacao_notas": "Variação recente da média",
        "mensalidade_bruta": "Valor de tabela (R$)", "bolsa_pct": "Desconto de bolsa (%)",
        "mensalidade_liquida": "Valor pago = bruta × (1 − bolsa)", "pagamentos_atrasados_6m": "Atrasos nos últimos 6 meses",
        "acessos_plataforma_30d": "Acessos ao ambiente online em 30 dias", "satisfacao_1a5": "Nota de satisfação (1–5)",
        TARGET: "1 = evadiu nos 30 dias seguintes",
    }
    use = {ID_COL: "Excluída (identificador)", DATE_COL: "Excluída (data)", TARGET: "Alvo"}
    st.dataframe(
        pd.DataFrame({
            "Coluna": df.columns,
            "Tipo": [str(t) for t in df.dtypes],
            "Descrição": [desc.get(col, "") for col in df.columns],
            "Uso": [use.get(col, "Feature") for col in df.columns],
        }),
        hide_index=True,
    )

# -------------------------- alvo e testes ------------------------------ #
left, right = st.columns([1, 2])
with left:
    counts = df[TARGET].value_counts().reindex([0, 1])
    fig = go.Figure(go.Pie(
        labels=["Permaneceu", "Evadiu"], values=counts, hole=0.62, marker_colors=[PRIMARY, RISK],
        textinfo="percent", sort=False, hovertemplate="%{label}: %{value} alunos<extra></extra>",
    ))
    fig.update_layout(title="Distribuição do alvo", showlegend=True,
                      annotations=[dict(text=f"<b>{pct(rate)}</b><br>churn", showarrow=False, font_size=16)])
    chart(fig, 330)
with right:
    tests = univariate_tests(df)
    st.markdown("**Associação de cada variável com o churn**")
    st.dataframe(
        pd.DataFrame({
            "Variável": tests["variavel"].map(label),
            "Mediana (evadiu)": tests["mediana_churn"],
            "Mediana (permaneceu)": tests["mediana_ativos"],
            "Correlação": tests["correlacao"],
            "p-valor": tests["p_valor"],
            "p < 0,05": tests["significativo_5pct"],
        }),
        hide_index=True,
        height=300,
        column_config={
            "Mediana (evadiu)": st.column_config.NumberColumn(format="%.2f"),
            "Mediana (permaneceu)": st.column_config.NumberColumn(format="%.2f"),
            "Correlação": st.column_config.NumberColumn(format="%.3f", help="Ponto-bisserial com o alvo"),
            "p-valor": st.column_config.NumberColumn(format="%.4f"),
        },
    )
    st.caption("Mann-Whitney para numéricas e qui-quadrado para curso. Testes univariados não controlam "
               "a influência das outras variáveis.")


# --------------------------- segmentos --------------------------------- #
def segment_chart(col: str, height: int = 300, key_prefix: str = "seg") -> None:
    seg = churn_by_segment(df, col)
    x = [curso_label(s) for s in seg["segmento"]] if col == "curso" else seg["segmento"]
    colors = [RISK if r > rate else PRIMARY for r in seg["taxa_churn"]]
    fig = go.Figure(go.Bar(
        x=x, y=seg["taxa_churn"] * 100, marker_color=colors,
        error_y=dict(type="data", symmetric=False, color=MUTED, thickness=1,
                     array=(seg["ic_sup"] - seg["taxa_churn"]) * 100,
                     arrayminus=(seg["taxa_churn"] - seg["ic_inf"]) * 100),
        customdata=np.stack([seg["alunos"], seg["evadidos"]], axis=1),
        hovertemplate="%{x}<br>Churn: %{y:.1f}%<br>%{customdata[1]} de %{customdata[0]} alunos<extra></extra>",
    ))
    fig.add_hline(y=rate * 100, line_dash="dot", line_color=MUTED,
                  annotation_text=f"média {pct(rate)}", annotation_position="top left")
    fig.update_layout(title=label(col), yaxis_title="Churn (%)", yaxis_ticksuffix="%", showlegend=False,
                      xaxis_type="category")
    chart(fig, height, key=f"{key_prefix}_{col}")


section(
    "Taxa de churn por faixa",
    "Barras vermelhas ficam acima da média. As linhas finas são o intervalo de confiança de 95% (Wilson): "
    "faixas com poucos alunos têm incerteza maior.",
)
top_vars = [v for v in tests.loc[tests["significativo_5pct"], "variavel"] if v in NUM_FEATURES][:6]
for i in range(0, len(top_vars), 3):
    cols = st.columns(3)
    for col_name, holder in zip(top_vars[i:i + 3], cols):
        with holder:
            segment_chart(col_name)

# ----------------------------- insights -------------------------------- #
section("Principais achados", "Gerados a partir dos dados: faixa de maior versus menor churn em cada variável.")


def md_label(col: str) -> str:
    """Rótulo seguro para markdown ('$' viraria fórmula LaTeX)."""
    return label(col).replace("$", "\\$")


lines = []
for v in top_vars[:4]:
    seg = churn_by_segment(df, v)
    hi, lo = seg.loc[seg["taxa_churn"].idxmax()], seg.loc[seg["taxa_churn"].idxmin()]
    lines.append(
        f"- **{md_label(v)}**: churn de **{pct(hi['taxa_churn'])}** na faixa {hi['segmento']} "
        f"({int(hi['alunos'])} alunos) contra **{pct(lo['taxa_churn'])}** na faixa {lo['segmento']} "
        f"({int(lo['alunos'])} alunos)."
    )
ns = [md_label(v) for v in tests.loc[~tests["significativo_5pct"], "variavel"]]
lines.append(f"- **Sem associação significativa** a 5%: {', '.join(ns)}.")
st.markdown("\n".join(lines))

# ---------------------------- explorador ------------------------------- #
section("Explorador de variáveis")
opts = NUM_FEATURES + CAT_FEATURES
var = st.selectbox("Variável", opts, format_func=label, index=opts.index("frequencia_pct"))
left, right = st.columns(2)
with left:
    segment_chart(var, 340, key_prefix="explorer")
with right:
    if var in CAT_FEATURES:
        ct = pd.crosstab(df[var].map(curso_label), df[TARGET])
        fig = go.Figure()
        fig.add_bar(x=ct.index, y=ct[0], name="Permaneceu", marker_color=PRIMARY)
        fig.add_bar(x=ct.index, y=ct[1], name="Evadiu", marker_color=RISK)
        fig.update_layout(title="Alunos por curso", barmode="stack", yaxis_title="Alunos")
    else:
        fig = go.Figure()
        for val, name, color in [(0, "Permaneceu", PRIMARY), (1, "Evadiu", RISK)]:
            fig.add_box(x=df.loc[df[TARGET] == val, var], name=name, marker_color=color, boxmean=True,
                        orientation="h")
        fig.update_layout(title=f"Distribuição de {label(var)}", xaxis_title=label(var), showlegend=False)
    chart(fig, 340, key="explorer_dist")

# --------------------------- correlações ------------------------------- #
section(
    "Correlação entre variáveis numéricas",
    "Mensalidade líquida deriva de mensalidade bruta e bolsa, por isso as três são correlacionadas.",
)
corr = df[NUM_FEATURES + [TARGET]].corr()
names = [label(c) for c in corr.columns]
fig = go.Figure(go.Heatmap(
    z=corr.values, x=names, y=names, zmin=-1, zmax=1,
    colorscale=[[0, PRIMARY], [0.5, "#F8FAFC"], [1, RISK]],
    text=np.round(corr.values, 2), texttemplate="%{text}", textfont_size=10,
    hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
))
fig.update_layout(yaxis_autorange="reversed")
chart(fig, 520)
st.caption(f"Base: {len(df)} alunos. Correlação de Pearson; valores próximos de zero não excluem relações não lineares "
           f"(ex.: limiar de corte). Prevalência do alvo: {num(rate, 3)}.")
