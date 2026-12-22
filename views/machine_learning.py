import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import FEATURES, MODEL_LABELS
from src.modeling import classification_metrics
from src.ui import (
    MODEL_COLORS, MUTED, PRIMARY, RISK, SAFE, chart, get_data, get_metrics, get_model, get_shap_test,
    get_test_predictions, hero, label, note, num, pct, section, shap_waterfall,
)

hero("Machine Learning", "Comparação de modelos, avaliação honesta e explicabilidade com SHAP.")
m = get_metrics()
art = get_model()
ds = m["dataset"]
sel = m["selected_model"]
preds = get_test_predictions()
y_te = preds["y_true"].to_numpy()

note(
    f"<b>Protocolo:</b> divisão estratificada 75/25 ({ds['train_rows']} treino · {ds['test_rows']} teste, "
    f"{ds['train_positives']} e {ds['test_positives']} evasões). Pré-processamento dentro de <code>Pipeline</code> "
    f"(imputação, padronização, one-hot). Validação cruzada estratificada de 5 folds só no treino para escolher o "
    f"modelo ({m['selection_rule']}) e o limiar ({m['threshold_rule']}). O teste é usado uma única vez. "
    f"<code>aluno_id</code>, <code>data_referencia</code> e o alvo não entram como features."
)

# --------------------------- tabelas ----------------------------------- #
lr_ci, rf_ci = m["models"]["logreg"]["test_ci95"]["pr_auc"], m["models"]["rf"]["test_ci95"]["pr_auc"]
overlap = lr_ci[0] <= rf_ci[1] and rf_ci[0] <= lr_ci[1]
left, right = st.columns([1.2, 1])
with left:
    section("Validação cruzada (treino)", "Média ± desvio padrão nos 5 folds. Critério de seleção: PR-AUC.")
    st.dataframe(
        pd.DataFrame([
            {"Modelo": r["label"],
             "ROC-AUC": f"{num(r['cv']['roc_auc_mean'])} ± {num(r['cv']['roc_auc_std'])}",
             "PR-AUC": f"{num(r['cv']['pr_auc_mean'])} ± {num(r['cv']['pr_auc_std'])}",
             "Selecionado": "✅" if k == sel else ""}
            for k, r in m["models"].items()
        ]),
        hide_index=True,
    )
with right:
    section(f"Por que {m['models'][sel]['label']}?")
    st.markdown(
        "Teve o maior PR-AUC médio na validação cruzada, a métrica mais informativa com classes desbalanceadas. "
        + ("No teste, os intervalos de confiança de Regressão Logística e Random Forest se sobrepõem: "
           f"a diferença não é conclusiva com {ds['test_positives']} evasões no teste. Com desempenho equivalente, "
           "o modelo mais simples e interpretável é preferível. " if overlap else "")
        + "Ambos superam o baseline, cujo PR-AUC é igual à taxa de churn."
    )

section("Conjunto de teste", "Limiar de cada modelo definido no treino. Entre parênteses: IC 95% por bootstrap (1.000 reamostragens).")
rows = []
for k, r in m["models"].items():
    t, ci = r["test"], r["test_ci95"]
    rows.append({
        "Modelo": r["label"], "Limiar": num(r["threshold"], 3),
        **{name: f"{num(t[key])} ({num(ci[key][0], 2)}–{num(ci[key][1], 2)})"
           for name, key in [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"),
                             ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]},
        "Brier": num(t["brier"]),
    })
st.dataframe(pd.DataFrame(rows), hide_index=True)

# ------------------------- barras de métricas -------------------------- #
metric_keys = [("Precision", "precision"), ("Recall", "recall"), ("F1", "f1"), ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc")]
fig = go.Figure()
for k, r in m["models"].items():
    vals = [r["test"][key] for _, key in metric_keys]
    lo = [r["test"][key] - r["test_ci95"][key][0] for _, key in metric_keys]
    hi = [r["test_ci95"][key][1] - r["test"][key] for _, key in metric_keys]
    fig.add_bar(x=[n for n, _ in metric_keys], y=vals, name=r["label"], marker_color=MODEL_COLORS[k],
                error_y=dict(type="data", array=hi, arrayminus=lo, color=MUTED, thickness=1),
                hovertemplate="%{x}: %{y:.3f}<extra>" + r["label"] + "</extra>")
fig.update_layout(title="Métricas no teste com IC 95%", barmode="group", yaxis_range=[0, 1.05])
chart(fig, 360)

# ------------------------------ curvas --------------------------------- #
left, right = st.columns(2)
with left:
    fig = go.Figure()
    for k in m["models"]:
        fpr, tpr, _ = roc_curve(y_te, preds[f"proba_{k}"])
        fig.add_scatter(x=fpr, y=tpr, name=f"{MODEL_LABELS[k]} ({num(m['models'][k]['test']['roc_auc'])})",
                        line=dict(color=MODEL_COLORS[k], width=3 if k == sel else 2))
    fig.add_scatter(x=[0, 1], y=[0, 1], name="Aleatório", line=dict(color=MUTED, dash="dot"), showlegend=False)
    fig.update_layout(title="Curva ROC (teste)", xaxis_title="Taxa de falsos positivos", yaxis_title="Recall")
    chart(fig, 380)
with right:
    fig = go.Figure()
    for k in m["models"]:
        p, r_, _ = precision_recall_curve(y_te, preds[f"proba_{k}"])
        fig.add_scatter(x=r_, y=p, name=f"{MODEL_LABELS[k]} ({num(m['models'][k]['test']['pr_auc'])})",
                        line=dict(color=MODEL_COLORS[k], width=3 if k == sel else 2, shape="hv"))
    fig.add_hline(y=y_te.mean(), line_dash="dot", line_color=MUTED, annotation_text="taxa de churn")
    fig.update_layout(title="Curva Precision-Recall (teste)", xaxis_title="Recall", yaxis_title="Precision",
                      yaxis_range=[0, 1.05])
    chart(fig, 380)

# ------------------------ matriz de confusão --------------------------- #
section(
    "Matriz de confusão e limiar de decisão",
    "O limiar oficial vem do treino. Mover o controle mostra o trade-off entre achar mais evasões (recall) "
    "e abordar menos alunos à toa (precision); não use o valor ajustado aqui para reportar desempenho.",
)
a, b = st.columns([1, 2])
model_key = a.selectbox("Modelo", list(m["models"]), index=list(m["models"]).index(sel), format_func=MODEL_LABELS.get)
official = m["models"][model_key]["threshold"]
thr = a.slider("Limiar", 0.01, 0.99, float(round(official, 2)), 0.01, key=f"thr_{model_key}")
cm = classification_metrics(y_te, preds[f"proba_{model_key}"], thr)
a.markdown(
    f"Limiar oficial: **{num(official, 3)}**  \n"
    f"Precision **{pct(cm['precision'])}** · Recall **{pct(cm['recall'])}** · F1 **{num(cm['f1'])}**  \n"
    f"Alunos sinalizados: **{cm['tp'] + cm['fp']}** de {len(y_te)}"
)
with b:
    z = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
    txt = [[f"VN<br><b>{cm['tn']}</b>", f"FP<br><b>{cm['fp']}</b>"], [f"FN<br><b>{cm['fn']}</b>", f"VP<br><b>{cm['tp']}</b>"]]
    fig = go.Figure(go.Heatmap(
        z=z, x=["Previsto: permanece", "Previsto: evade"], y=["Real: permaneceu", "Real: evadiu"],
        text=txt, texttemplate="%{text}", textfont_size=16, colorscale=[[0, "#EEF2FF"], [1, PRIMARY]],
        showscale=False, hovertemplate="%{y} · %{x}: %{z}<extra></extra>",
    ))
    fig.update_layout(yaxis_autorange="reversed", title=f"{MODEL_LABELS[model_key]} · limiar {num(thr, 2)}")
    chart(fig, 320)

# ------------------------------- SHAP ---------------------------------- #
unit = art["shap_unit"]
shap_te = get_shap_test()
data = get_data().set_index("aluno_id")
vals = data.loc[shap_te["aluno_id"], FEATURES].reset_index(drop=True)
sv = shap_te[FEATURES]
imp = sv.abs().mean().sort_values()

section(
    f"Explicabilidade global — {m['models'][sel]['label']}",
    f"Valores SHAP no conjunto de teste, em {unit}. As variáveis de curso (one-hot) foram somadas em 'Curso'. "
    "SHAP explica o modelo, não a realidade: um fator importante para o modelo não é necessariamente causa.",
)
left, right = st.columns([1, 1.3])
with left:
    fig = go.Figure(go.Bar(x=imp.values, y=[label(f) for f in imp.index], orientation="h", marker_color=PRIMARY,
                           hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Importância média |SHAP|", xaxis_title=f"Média |SHAP| ({unit})")
    chart(fig, 430)
with right:
    rng = np.random.default_rng(0)
    fig = go.Figure()
    for i, f in enumerate(imp.index):
        jitter = rng.uniform(-0.3, 0.3, len(sv))
        if f == "curso":
            fig.add_scatter(x=sv[f], y=i + jitter, mode="markers", marker=dict(color="#94A3B8", size=5, opacity=.7),
                            text=vals[f], hovertemplate="Curso %{text}<br>SHAP %{x:.3f}<extra></extra>", showlegend=False)
            continue
        v = vals[f].astype(float)
        norm = (v.rank(pct=True)).to_numpy()
        fig.add_scatter(
            x=sv[f], y=i + jitter, mode="markers", showlegend=False,
            marker=dict(color=norm, colorscale=[[0, SAFE], [0.5, "#CBD5E1"], [1, RISK]], cmin=0, cmax=1, size=5,
                        opacity=.8, colorbar=dict(title="Valor", tickvals=[0, 1], ticktext=["baixo", "alto"],
                                                  len=.6) if i == len(imp) - 1 else None,
                        showscale=i == len(imp) - 1),
            text=v, hovertemplate=f"{label(f)} = " + "%{text}<br>SHAP %{x:.3f}<extra></extra>",
        )
    fig.update_layout(title="Distribuição dos efeitos (beeswarm)", xaxis_title=f"SHAP ({unit})",
                      yaxis=dict(tickvals=list(range(len(imp))), ticktext=[label(f) for f in imp.index]))
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    chart(fig, 430)
st.caption("Cor = valor da variável (verde baixo, vermelho alto). Pontos à direita aumentam o risco previsto.")

section("Explicabilidade individual", "Escolha um aluno do teste para ver por que o modelo deu essa probabilidade.")
order = preds.sort_values(f"proba_{sel}", ascending=False)["aluno_id"].tolist()
aluno = st.selectbox("Aluno (ordenado por risco)", order, format_func=lambda a: (
    f"{a} · prob. {pct(preds.set_index('aluno_id').loc[a, f'proba_{sel}'])} · "
    f"{'evadiu' if preds.set_index('aluno_id').loc[a, 'y_true'] == 1 else 'permaneceu'}"))
row = shap_te.set_index("aluno_id").loc[aluno]
prob = preds.set_index("aluno_id").loc[aluno, f"proba_{sel}"]
fig = shap_waterfall(row[FEATURES], data.loc[aluno, FEATURES], float(row["base_value"]), unit,
                     f"{aluno} · probabilidade prevista {pct(prob)}")
chart(fig, 430, key="ml_waterfall")
st.caption(
    ("Em log-odds, as contribuições somadas ao valor base resultam no logit da probabilidade."
     if unit == "log-odds" else "As contribuições somadas ao valor base resultam na probabilidade prevista.")
    + f" Resultado real: {'evadiu' if preds.set_index('aluno_id').loc[aluno, 'y_true'] == 1 else 'permaneceu'}."
)
