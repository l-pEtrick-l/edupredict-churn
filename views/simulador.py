import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import FEATURES, NUM_FEATURES
from src.interventions import risk_tier, suggest
from src.modeling import explain
from src.ui import (
    MUTED, PRIMARY, RISK, SAFE, TIER_COLORS, WARN, brl, chart, curso_label, get_data, get_explainer,
    get_metrics, get_model, hero, kpi, label, note, num, pct, section, shap_waterfall,
)

hero("Simulador Preditivo", "Monte um perfil de aluno e veja o risco, os fatores e as ações sugeridas.")
m = get_metrics()
art = get_model()
pipe, thr, prev, unit = art["pipeline"], art["threshold"], art["prevalence_train"], art["shap_unit"]
data = get_data().set_index("aluno_id")

note(
    f"Modelo: <b>{art['model_label']}</b>, o mesmo avaliado no conjunto de teste. "
    "Os controles ficam dentro da faixa observada na base para evitar extrapolação. "
    "A mensalidade líquida é calculada a partir da bruta e da bolsa."
)

INT_FEATURES = ["meses_matriculado", "mensalidade_bruta", "bolsa_pct", "pagamentos_atrasados_6m",
                "acessos_plataforma_30d", "satisfacao_1a5"]
INPUTS = [f for f in FEATURES if f != "mensalidade_liquida"]


def profile_from(source: str) -> dict:
    if source == "Perfil mediano":
        row = data[NUM_FEATURES].median().to_dict()
        row["curso"] = data["curso"].mode().iloc[0]
        row["mensalidade_bruta"], row["bolsa_pct"] = 950, 0
    else:
        row = data.loc[source, FEATURES].to_dict()
    out = {}
    for f in INPUTS:
        v = row[f]
        out[f] = v if f == "curso" else (int(round(float(v))) if f in INT_FEATURES else round(float(v), 2))
    return out


def load_profile() -> None:
    for f, v in profile_from(st.session_state["sim_source"]).items():
        st.session_state[f"sim_{f}"] = v


if "sim_source" not in st.session_state:
    st.session_state["sim_source"] = "Perfil mediano"
    load_profile()

st.selectbox("Ponto de partida", ["Perfil mediano", *data.index.tolist()], key="sim_source", on_change=load_profile,
             help="Carrega os valores de um aluno da base; depois ajuste os controles.")

rng = {f: (data[f].min(), data[f].max()) for f in NUM_FEATURES}
with st.container(border=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Acadêmico**")
        st.slider(label("frequencia_pct"), float(rng["frequencia_pct"][0]), 100.0, step=0.1, key="sim_frequencia_pct")
        st.slider(label("media_notas"), float(rng["media_notas"][0]), 10.0, step=0.01, key="sim_media_notas")
        st.slider(label("variacao_notas"), float(rng["variacao_notas"][0]), float(rng["variacao_notas"][1]),
                  step=0.01, key="sim_variacao_notas", help="Diferença recente na média de notas.")
    with c2:
        st.markdown("**Engajamento**")
        st.slider(label("acessos_plataforma_30d"), 0, int(rng["acessos_plataforma_30d"][1]), key="sim_acessos_plataforma_30d")
        st.slider(label("satisfacao_1a5"), 1, 5, key="sim_satisfacao_1a5")
        st.slider(label("meses_matriculado"), 1, int(rng["meses_matriculado"][1]), key="sim_meses_matriculado")
    with c3:
        st.markdown("**Financeiro e curso**")
        st.selectbox(label("curso"), sorted(data["curso"].unique()), format_func=curso_label, key="sim_curso")
        st.select_slider(label("mensalidade_bruta"), sorted(int(v) for v in data["mensalidade_bruta"].unique()),
                         format_func=lambda v: brl(v), key="sim_mensalidade_bruta")
        st.select_slider(label("bolsa_pct"), sorted(int(v) for v in data["bolsa_pct"].unique()),
                         format_func=lambda v: f"{v}%", key="sim_bolsa_pct")
        st.slider(label("pagamentos_atrasados_6m"), 0, int(rng["pagamentos_atrasados_6m"][1]),
                  key="sim_pagamentos_atrasados_6m")

profile = {f: st.session_state[f"sim_{f}"] for f in INPUTS}
profile["mensalidade_liquida"] = profile["mensalidade_bruta"] * (1 - profile["bolsa_pct"] / 100)
X = pd.DataFrame([profile])[FEATURES]
prob = float(pipe.predict_proba(X)[:, 1][0])
tier = risk_tier(prob, thr, prev)

# ------------------------------ resultado ------------------------------ #
left, right = st.columns([1, 1.4])
with left:
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=prob * 100, number=dict(suffix="%", valueformat=".1f", font=dict(size=44)),
        gauge=dict(
            axis=dict(range=[0, 100], ticksuffix="%"),
            bar=dict(color=TIER_COLORS[tier], thickness=0.3),
            steps=[dict(range=[0, prev * 100], color="#DCFCE7"), dict(range=[prev * 100, thr * 100], color="#FEF3C7"),
                   dict(range=[thr * 100, 100], color="#FFE4E6")],
            threshold=dict(line=dict(color=RISK, width=3), thickness=0.8, value=thr * 100),
        ),
        title=dict(text="Probabilidade de churn em 30 dias", font=dict(size=15)),
    ))
    chart(fig, 300, key="gauge")
    k1, k2 = st.columns(2)
    kpi(k1, "Nível de risco", tier, f"Limiar do modelo: {pct(thr)}", TIER_COLORS[tier])
    kpi(k2, "Receita em risco", brl(prob * profile["mensalidade_liquida"], 2),
        f"Mensalidade líquida {brl(profile['mensalidade_liquida'], 2)}", WARN)
    st.caption(f"Taxa média de churn no treino: {pct(prev)}. Este perfil tem {num(prob / prev, 1)}× o risco médio.")
with right:
    sv, base = explain(get_explainer(), pipe, X)
    contrib = sv.iloc[0]
    chart(shap_waterfall(contrib, X.iloc[0], float(base[0]), unit, "Por que este risco? (SHAP)"), 420, key="sim_wf")

# ------------------------------ ações ---------------------------------- #
section("Intervenções sugeridas", "Ligadas aos fatores que mais elevam o risco deste perfil. São hipóteses a testar, não garantias.")
actions = suggest(contrib, top_n=3)
if tier == "Baixo" or not actions:
    st.success("Risco abaixo da média. Sugestão: manter o acompanhamento de rotina.", icon=":material/check_circle:")
if actions and tier != "Baixo":
    cols = st.columns(len(actions))
    for col, a in zip(cols, actions):
        col.markdown(
            f'<div class="ep-action"><b>{a["acao"]}</b><br>{a["detalhe"]}<br><span>Fator: {label(a["fator"])} · '
            f'Responsável: {a["responsavel"]}</span></div>',
            unsafe_allow_html=True,
        )

# --------------------------- sensibilidade ----------------------------- #
section(
    "Sensibilidade do modelo",
    "Varia uma variável e mantém as outras fixas. Mostra como o MODELO reage, não o efeito causal de uma ação real.",
)
choices = [f for f in NUM_FEATURES if f not in ("mensalidade_liquida",)]
var = st.selectbox("Variável", choices, index=choices.index("frequencia_pct"), format_func=label, key="sens_var")
lo, hi = rng[var]
grid = np.unique(np.linspace(lo, hi, 60).round(2)) if var not in INT_FEATURES else np.arange(int(lo), int(hi) + 1)
if var in ("mensalidade_bruta", "bolsa_pct"):
    grid = np.array(sorted(data[var].unique()))
Xg = pd.concat([X] * len(grid), ignore_index=True)
Xg[var] = grid
Xg["mensalidade_liquida"] = Xg["mensalidade_bruta"] * (1 - Xg["bolsa_pct"] / 100)
pg = pipe.predict_proba(Xg[FEATURES])[:, 1]
fig = go.Figure()
fig.add_scatter(x=grid, y=pg * 100, mode="lines+markers" if len(grid) < 15 else "lines",
                line=dict(color=PRIMARY, width=3), name="Probabilidade",
                hovertemplate=f"{label(var)} = " + "%{x}<br>Prob.: %{y:.1f}%<extra></extra>")
fig.add_hline(y=thr * 100, line_dash="dash", line_color=RISK, annotation_text="limiar (risco alto)")
fig.add_hline(y=prev * 100, line_dash="dot", line_color=SAFE, annotation_text="taxa média")
fig.add_vline(x=float(X.iloc[0][var]), line_color=MUTED, annotation_text="valor atual",
              annotation_position="bottom right")
fig.update_layout(xaxis_title=label(var), yaxis_title="Probabilidade de churn (%)", yaxis_ticksuffix="%",
                  showlegend=False)
chart(fig, 340, key="sens")
