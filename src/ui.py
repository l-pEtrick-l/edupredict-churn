"""Componentes visuais e carregamento em cache compartilhados pelas páginas."""
from __future__ import annotations

import json

import joblib
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src import train
from src.config import CURSO_LABELS, LABELS
from src.data import load_data
from src.modeling import make_explainer

# ------------------------------- paleta -------------------------------- #
PRIMARY = "#4F46E5"
TEAL = "#0D9488"
RISK = "#E11D48"
SAFE = "#10B981"
WARN = "#F59E0B"
MUTED = "#64748B"
INK = "#0F172A"
GRID = "#E5E7EB"
MODEL_COLORS = {"dummy": "#94A3B8", "logreg": PRIMARY, "rf": TEAL}
TIER_COLORS = {"Alto": RISK, "Médio": WARN, "Baixo": SAFE}

pio.templates["edupredict"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, Segoe UI, system-ui, sans-serif", size=13, color=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=[PRIMARY, TEAL, RISK, WARN, "#8B5CF6", "#0EA5E9"],
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, automargin=True),
        margin=dict(l=10, r=10, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, xanchor="left"),
        hoverlabel=dict(font_family="Inter, Segoe UI, sans-serif"),
        title=dict(font=dict(size=15, color=INK), x=0, xanchor="left", y=0.98, yanchor="top", yref="container"),
    )
)
pio.templates.default = "edupredict"

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: -0.02em;}
.ep-hero {display:flex; align-items:center; justify-content:space-between; gap:1rem; margin-bottom:.4rem;}
.ep-hero h1 {font-size: 1.9rem; margin: 0; color: #0F172A;}
.ep-hero p {margin: .2rem 0 0 0; color: #64748B; font-size: .98rem;}
.ep-badge {display:inline-block; padding: .28rem .7rem; border-radius: 999px; font-size: .72rem;
  font-weight: 700; letter-spacing: .06em; background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A;
  white-space: nowrap;}
.ep-kpi {background:#FFFFFF; border:1px solid #E5E7EB; border-left:4px solid var(--c, #4F46E5);
  border-radius:14px; padding:16px 18px; box-shadow:0 1px 2px rgba(15,23,42,.05); height:100%;}
.ep-kpi .l {font-size:.74rem; text-transform:uppercase; letter-spacing:.05em; color:#64748B; font-weight:600;}
.ep-kpi .v {font-size:1.65rem; font-weight:750; color:#0F172A; margin-top:.15rem; line-height:1.2;}
.ep-kpi .s {font-size:.8rem; color:#64748B; margin-top:.2rem;}
.ep-note {background:#EEF2FF; border:1px solid #C7D2FE; color:#312E81; border-radius:12px;
  padding:.75rem 1rem; font-size:.9rem; margin:.4rem 0 1rem 0;}
.ep-section {font-size:1.12rem; font-weight:700; color:#0F172A; margin:1.4rem 0 .3rem 0;}
.ep-caption {color:#64748B; font-size:.85rem; margin-top:-.2rem; margin-bottom:.6rem;}
.ep-action {background:#FFFFFF; border:1px solid #E5E7EB; border-radius:12px; padding:.7rem .9rem; margin-bottom:.5rem;}
.ep-action b {color:#0F172A;} .ep-action span {color:#64748B; font-size:.84rem;}
section[data-testid="stSidebar"] {border-right: 1px solid #E5E7EB;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="ep-hero"><div><h1>{title}</h1><p>{subtitle}</p></div>'
        f'<span class="ep-badge">DADOS SINTÉTICOS</span></div>',
        unsafe_allow_html=True,
    )


def note(text: str) -> None:
    st.markdown(f'<div class="ep-note">{text}</div>', unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    st.markdown(f'<div class="ep-section">{title}</div>', unsafe_allow_html=True)
    if caption:
        st.markdown(f'<div class="ep-caption">{caption}</div>', unsafe_allow_html=True)


def kpi(col, label: str, value: str, sub: str = "", color: str = PRIMARY) -> None:
    col.markdown(
        f'<div class="ep-kpi" style="--c:{color}"><div class="l">{label}</div>'
        f'<div class="v">{value}</div><div class="s">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def chart(fig: go.Figure, height: int = 360, key: str | None = None) -> None:
    """Renderiza com o tema do projeto; reserva espaço para a legenda abaixo do título."""
    legend_traces = [
        t for t in fig.data
        if t.type not in ("heatmap", "indicator", "pie") and getattr(t, "showlegend", None) is not False
    ]
    has_legend = fig.layout.showlegend is not False and len(legend_traces) > 1
    two_line_title = bool(fig.layout.title.subtitle.text)
    fig.update_layout(height=height, margin_t=(95 if has_legend else 55) + (22 if two_line_title else 0))
    st.plotly_chart(fig, theme=None, key=key, config={"displayModeBar": False})


# ------------------------------ formatação ----------------------------- #
def brl(v: float, decimals: int = 0) -> str:
    s = f"{v:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"R$ {s}"


def pct(v: float, decimals: int = 1) -> str:
    return f"{v * 100:.{decimals}f}%".replace(".", ",")


def num(v: float, decimals: int = 3) -> str:
    return f"{v:.{decimals}f}".replace(".", ",")


def label(col: str) -> str:
    return LABELS.get(col, col)


def curso_label(c: str) -> str:
    return CURSO_LABELS.get(c, c)


# ------------------------------- dados --------------------------------- #
ARTIFACTS = [
    train.MODEL_PATH,
    train.METRICS_PATH,
    train.TEST_PRED_PATH,
    train.SHAP_TEST_PATH,
    train.BASE_SCORED_PATH,
]


@st.cache_resource(show_spinner=False)
def ensure_artifacts() -> bool:
    if not all(p.exists() for p in ARTIFACTS):
        with st.spinner("Primeira execução: treinando e avaliando os modelos (≈30 s)..."):
            train.run()
    return True


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    return load_data()


@st.cache_data(show_spinner=False)
def get_metrics() -> dict:
    ensure_artifacts()
    return json.loads(train.METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_model() -> dict:
    ensure_artifacts()
    return joblib.load(train.MODEL_PATH)


@st.cache_resource(show_spinner=False)
def get_explainer():
    art = get_model()
    return make_explainer(art["pipeline"], art["background"])


@st.cache_data(show_spinner=False)
def get_test_predictions() -> pd.DataFrame:
    ensure_artifacts()
    return pd.read_csv(train.TEST_PRED_PATH)


@st.cache_data(show_spinner=False)
def get_shap_test() -> pd.DataFrame:
    ensure_artifacts()
    return pd.read_csv(train.SHAP_TEST_PATH)


@st.cache_data(show_spinner=False)
def get_base_scored() -> pd.DataFrame:
    """Base inteira com probabilidade out-of-fold, SHAP e dados originais."""
    ensure_artifacts()
    scored = pd.read_csv(train.BASE_SCORED_PATH)
    return get_data().merge(scored, on="aluno_id", how="left")


# ---------------------------- gráficos SHAP ---------------------------- #
def shap_waterfall(contrib: pd.Series, values: pd.Series, base: float, unit: str, title: str) -> go.Figure:
    """Contribuições individuais ordenadas (estilo waterfall)."""
    order = contrib.abs().sort_values().index
    text = []
    for f in order:
        v = values[f]
        shown = curso_label(v) if f == "curso" else (f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else v)
        text.append(f"{label(f)} = {shown}")
    fig = go.Figure(
        go.Bar(
            x=contrib[order],
            y=text,
            orientation="h",
            marker_color=[RISK if v > 0 else SAFE for v in contrib[order]],
            hovertemplate="%{y}<br>Contribuição: %{x:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=title,
            subtitle=dict(text=f"Valor base (média do modelo): {num(base)} {unit} · vermelho aumenta o risco, "
                               "verde reduz", font=dict(color=MUTED, size=12)),
        ),
        xaxis_title=f"Contribuição SHAP ({unit})",
        showlegend=False,
    )
    fig.add_vline(x=0, line_color=MUTED, line_width=1)
    return fig
