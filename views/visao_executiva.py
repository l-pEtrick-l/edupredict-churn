import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURES, TARGET
from src.interventions import risk_tier, suggest
from src.ui import (
    MUTED, PRIMARY, RISK, SAFE, TEAL, TIER_COLORS, WARN, brl, chart, curso_label, get_base_scored,
    get_metrics, get_model, hero, kpi, label, note, num, pct, section,
)

hero("Visão Executiva", "Quanto a evasão custa, quem está em risco e onde agir primeiro.")

m = get_metrics()
art = get_model()
fin = m["financial_observed"]
sel = m["models"][m["selected_model"]]
thr, prev = art["threshold"], art["prevalence_train"]

base = get_base_scored()
shap_cols = [f"shap_{f}" for f in FEATURES]
base["receita_esperada"] = base["prob_churn"] * base["mensalidade_liquida"]
base["nivel"] = [risk_tier(p, thr, prev) for p in base["prob_churn"]]
top_driver = [
    (suggest(row.set_axis(FEATURES), top_n=1) or [{"fator": None, "acao": "Monitorar", "responsavel": "—"}])[0]
    for _, row in base[shap_cols].iterrows()
]
base["fator_principal"] = [label(d["fator"]) if d["fator"] else "—" for d in top_driver]
base["acao"] = [d["acao"] for d in top_driver]
base["responsavel"] = [d["responsavel"] for d in top_driver]

# ------------------------------- KPIs ---------------------------------- #
section("Situação observada", "Rótulo real da base (churn nos 30 dias após a data de referência).")
c = st.columns(4)
kpi(c[0], "Alunos na base", f"{fin['alunos']:,}".replace(",", "."), "1 foto mensal (31/10/2026)")
kpi(c[1], "Taxa de churn", pct(fin["taxa_churn"]), f"{fin['evadidos']} alunos evadiram", RISK)
kpi(c[2], "Receita líquida mensal", brl(fin["receita_mensal_liquida"]), "Soma das mensalidades líquidas", TEAL)
kpi(
    c[3], "Receita mensal perdida", brl(fin["receita_mensal_evadidos"]),
    f"{pct(fin['pct_receita_evadidos'])} da receita líquida", RISK,
)

alto = base[base["nivel"] == "Alto"]
section(
    "Visão do modelo",
    f"{sel['label']}. Probabilidades out-of-fold: cada aluno é pontuado por um modelo que não o viu no treino.",
)
c = st.columns(4)
kpi(c[0], "Receita esperada em risco", brl(base["receita_esperada"].sum()), "Σ prob. × mensalidade líquida", WARN)
kpi(c[1], "Alunos em risco alto", f"{len(alto)}", f"{brl(alto['mensalidade_liquida'].sum())}/mês · limiar {num(thr, 2)}", RISK)
t, ci = sel["test"], sel["test_ci95"]
kpi(c[2], "Recall no teste", pct(t["recall"]), f"IC95% {pct(ci['recall'][0], 0)}–{pct(ci['recall'][1], 0)} · {t['tp']} de {t['tp'] + t['fn']} evasões")
kpi(
    c[3], "PR-AUC no teste", f"{t['pr_auc']:.3f}".replace(".", ","),
    f"Baseline (taxa de churn): {m['models']['dummy']['test']['pr_auc']:.3f}".replace(".", ","), PRIMARY,
)

# ------------------------- receita por curso / nível ------------------- #
left, right = st.columns(2)
with left:
    by_c = (
        base.assign(perdida=np.where(base[TARGET] == 1, base["mensalidade_liquida"], 0.0))
        .groupby("curso")
        .agg(perdida=("perdida", "sum"), esperada=("receita_esperada", "sum"), taxa=(TARGET, "mean"), n=(TARGET, "size"))
        .reset_index()
        .sort_values("perdida", ascending=False)
    )
    x = [curso_label(v) for v in by_c["curso"]]
    fig = go.Figure()
    fig.add_bar(x=x, y=by_c["perdida"], name="Perdida (observada)", marker_color=RISK,
                customdata=np.stack([by_c["taxa"] * 100, by_c["n"]], axis=1),
                hovertemplate="%{x}<br>R$ %{y:,.0f}<br>Churn: %{customdata[0]:.1f}% de %{customdata[1]} alunos<extra></extra>")
    fig.add_bar(x=x, y=by_c["esperada"], name="Esperada (modelo)", marker_color=WARN,
                hovertemplate="%{x}<br>R$ %{y:,.0f}<extra></extra>")
    fig.update_layout(title="Receita mensal em risco por curso", barmode="group", yaxis_tickprefix="R$ ",
                      separators=",.")
    chart(fig, 340)
    st.caption("A diferença de churn entre cursos não é estatisticamente significativa (qui-quadrado, p ≈ "
               + f"{next(r['p_valor'] for r in m['univariate_tests'] if r['variavel'] == 'curso'):.2f}".replace(".", ",") + ").")
with right:
    order = ["Alto", "Médio", "Baixo"]
    tiers = base.groupby("nivel").agg(alunos=("aluno_id", "size"), receita=("mensalidade_liquida", "sum"),
                                      esperada=("receita_esperada", "sum")).reindex(order)
    fig = go.Figure(go.Bar(
        x=order, y=tiers["alunos"], marker_color=[TIER_COLORS[o] for o in order],
        text=[f"{int(a)} alunos<br>{brl(r)}/mês" for a, r in zip(tiers["alunos"], tiers["receita"])],
        textposition="outside", hovertemplate="%{x}: %{y} alunos<extra></extra>",
    ))
    fig.update_layout(title="Alunos por nível de risco", yaxis_title="Alunos",
                      yaxis_range=[0, tiers["alunos"].max() * 1.25])
    chart(fig, 340)
    st.caption(f"Alto: probabilidade ≥ limiar do modelo ({num(thr, 2)}). "
               f"Médio: acima da taxa média de churn ({num(prev, 2)}). Baixo: abaixo da taxa média.")

# ------------------------- curva de captura ---------------------------- #
section(
    "Priorização: quanto da receita perdida a equipe alcança",
    "Alunos ordenados pelo risco. Eixo Y: parcela da receita dos alunos que de fato evadiram. "
    "A diagonal é a abordagem aleatória.",
)
lost = np.where(base[TARGET] == 1, base["mensalidade_liquida"], 0.0)


def capture(score: pd.Series) -> np.ndarray:
    order_idx = np.argsort(-score.to_numpy(), kind="stable")
    return np.concatenate([[0], np.cumsum(lost[order_idx]) / lost.sum()])


xs = np.linspace(0, 1, len(base) + 1)
cap_prob, cap_rev = capture(base["prob_churn"]), capture(base["receita_esperada"])
fig = go.Figure()
fig.add_scatter(x=xs * 100, y=cap_rev * 100, name="Priorizar por receita esperada", line=dict(color=TEAL, width=3))
fig.add_scatter(x=xs * 100, y=cap_prob * 100, name="Priorizar por probabilidade", line=dict(color=PRIMARY, width=3))
fig.add_scatter(x=[0, 100], y=[0, 100], name="Aleatório", line=dict(color=MUTED, dash="dot"))
fig.update_layout(xaxis_title="% da base contatada", yaxis_title="% da receita perdida alcançada",
                  xaxis_ticksuffix="%", yaxis_ticksuffix="%", hovermode="x unified")
chart(fig, 380)

# ------------------------------ ROI ------------------------------------ #
section(
    "Simulação de retorno da campanha de retenção",
    "Cenário hipotético. Os contatados e as evasões alcançadas vêm dos dados; custo, taxa de sucesso e "
    "meses preservados são premissas que a instituição precisa validar (idealmente com grupo de controle).",
)
with st.container(border=True):
    a, b, c_, d, e = st.columns(5)
    capacidade = a.slider("Base contatada (%)", 5, 50, 20, 5)
    criterio = b.selectbox("Priorizar por", ["Receita esperada", "Probabilidade"])
    custo = c_.number_input("Custo por aluno (R$)", 0, 2000, 80, 10, help="Premissa: horas da equipe, bônus, etc.")
    sucesso = d.slider("Evasões evitadas (%)", 0, 100, 25, 5, help="Premissa: parte dos evadidos contatados que fica.")
    meses = e.slider("Meses de receita preservados", 1, 24, 6)

    col = "receita_esperada" if criterio == "Receita esperada" else "prob_churn"
    n_contato = int(round(len(base) * capacidade / 100))
    alvo = base.sort_values(col, ascending=False, kind="stable").head(n_contato)
    alcancados = alvo[alvo[TARGET] == 1]
    receita_alcancada = alcancados["mensalidade_liquida"].sum()
    preservada = receita_alcancada * sucesso / 100 * meses
    custo_total = n_contato * custo
    liquido = preservada - custo_total
    r = st.columns(4)
    kpi(r[0], "Alunos contatados", f"{n_contato}", f"{len(alcancados)} evadiriam ({pct(len(alcancados) / max(n_contato, 1))})")
    kpi(r[1], "Receita mensal alcançada", brl(receita_alcancada),
        f"{pct(receita_alcancada / fin['receita_mensal_evadidos'])} da receita perdida", TEAL)
    kpi(r[2], "Receita preservada (cenário)", brl(preservada), f"Custo da campanha: {brl(custo_total)}", WARN)
    kpi(r[3], "Resultado líquido (cenário)", brl(liquido),
        f"ROI {pct(liquido / custo_total, 0) if custo_total else '—'}", SAFE if liquido >= 0 else RISK)

# ------------------------ plano de ação -------------------------------- #
section("Plano de ação para alunos de risco alto", "Intervenção ligada ao fator que mais eleva o risco de cada aluno (SHAP).")
left, right = st.columns([1, 1])
plan = (
    alto.groupby(["acao", "responsavel"])
    .agg(alunos=("aluno_id", "size"), receita=("mensalidade_liquida", "sum"))
    .reset_index()
    .sort_values("alunos")
)
with left:
    fig = go.Figure(go.Bar(
        x=plan["alunos"], y=plan["acao"], orientation="h", marker_color=PRIMARY,
        text=plan["alunos"], textposition="outside", cliponaxis=False,
        customdata=np.stack([plan["responsavel"], [brl(r) for r in plan["receita"]]], axis=1),
        hovertemplate="%{y}<br>%{x} alunos · %{customdata[1]}/mês<br>%{customdata[0]}<extra></extra>",
    ))
    fig.update_layout(title="Alunos de risco alto por ação principal", xaxis_title="Alunos", yaxis_title=None,
                      xaxis_range=[0, plan["alunos"].max() * 1.15])
    chart(fig, 340)
with right:
    by_owner = (
        plan.groupby("responsavel").agg(alunos=("alunos", "sum"), receita=("receita", "sum"))
        .reset_index().sort_values("receita", ascending=False)
    )
    st.markdown("**Carga por área responsável**")
    st.dataframe(
        pd.DataFrame({
            "Área": by_owner["responsavel"],
            "Alunos de risco alto": by_owner["alunos"],
            "Receita mensal envolvida (R$)": by_owner["receita"],
        }),
        hide_index=True,
        column_config={"Receita mensal envolvida (R$)": st.column_config.NumberColumn(format="localized")},
    )
    st.caption("Cada aluno é contado uma vez, na ação ligada ao seu principal fator de risco.")

st.markdown("**Fila de priorização: 15 maiores receitas esperadas em risco**")
top = base.sort_values("receita_esperada", ascending=False).head(15)
st.dataframe(
    pd.DataFrame({
        "Aluno": top["aluno_id"],
        "Curso": top["curso"].map(curso_label),
        "Prob. churn": top["prob_churn"],
        "Nível": top["nivel"],
        "Mensalidade líquida (R$)": top["mensalidade_liquida"],
        "Receita esperada em risco (R$)": top["receita_esperada"].round(2),
        "Fator principal": top["fator_principal"],
        "Ação sugerida": top["acao"],
        "Responsável": top["responsavel"],
    }),
    hide_index=True,
    column_config={
        "Prob. churn": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "Mensalidade líquida (R$)": st.column_config.NumberColumn(format="localized"),
        "Receita esperada em risco (R$)": st.column_config.NumberColumn(format="localized"),
    },
)
note(
    "<b>Leitura correta:</b> o modelo aponta <i>associações</i> entre comportamento e evasão, não causas. "
    "Uma ação só deve virar política depois de medir o efeito contra um grupo de controle. "
    "Alunos com bolsa integral têm receita líquida zero e caem no fim da lista por receita, "
    "mas a evasão deles tem custo social; use também a ordenação por probabilidade."
)
