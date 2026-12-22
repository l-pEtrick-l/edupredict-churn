"""Carga dos dados e funções de análise exploratória (EDA)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CAT_FEATURES, DATA_PATH, DATE_COL, ID_COL, NUM_FEATURES, TARGET

EXPECTED_COLUMNS = [ID_COL, DATE_COL, TARGET, *NUM_FEATURES, *CAT_FEATURES]

# Faixas usadas para ler a taxa de churn por segmento.
BINS = {
    "frequencia_pct": ([0, 60, 70, 80, 90, 100], ["≤60", "60–70", "70–80", "80–90", "90–100"]),
    "media_notas": ([0, 6, 7, 8, 10], ["≤6", "6–7", "7–8", "8–10"]),
    "variacao_notas": ([-10, -1, 0, 1, 10], ["< -1", "-1 a 0", "0 a 1", "> 1"]),
    "acessos_plataforma_30d": ([-1, 10, 20, 30, 100], ["0–10", "11–20", "21–30", "31+"]),
    "meses_matriculado": ([0, 6, 12, 24, 36, 48], ["1–6", "7–12", "13–24", "25–36", "37–48"]),
    "mensalidade_liquida": ([-1, 0, 500, 800, 1000, 1300], ["R$ 0", "1–500", "501–800", "801–1000", "1001–1300"]),
    "pagamentos_atrasados_6m": ([-1, 0, 1, 2, 100], ["0", "1", "2", "3+"]),
    "satisfacao_1a5": ([0, 2, 3, 4, 5], ["1–2", "3", "4", "5"]),
}


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """Lê o CSV e valida o esquema mínimo esperado."""
    df = pd.read_csv(path)
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no CSV: {sorted(missing)}")
    if df[ID_COL].duplicated().any():
        raise ValueError("Há alunos duplicados no CSV.")
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    return df


def wilson_ci(successes: np.ndarray, n: np.ndarray, z: float = 1.96):
    """Intervalo de confiança de Wilson (95%) para proporções."""
    successes = np.asarray(successes, dtype=float)
    n = np.asarray(n, dtype=float)
    p = np.divide(successes, n, out=np.zeros_like(n), where=n > 0)
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def churn_by_segment(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Taxa de churn por segmento (faixa ou categoria) com IC 95%."""
    if col in BINS:
        edges, labels = BINS[col]
        seg = pd.cut(df[col], bins=edges, labels=labels, include_lowest=True)
    else:
        seg = df[col].astype(str)
    out = (
        df.assign(segmento=seg)
        .groupby("segmento", observed=True)[TARGET]
        .agg(alunos="size", evadidos="sum")
        .reset_index()
    )
    out["taxa_churn"] = out["evadidos"] / out["alunos"]
    out["ic_inf"], out["ic_sup"] = wilson_ci(out["evadidos"].to_numpy(), out["alunos"].to_numpy())
    out["segmento"] = out["segmento"].astype(str)
    return out


def univariate_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Associação de cada variável com o churn (não implica causalidade).

    Numéricas: mediana por classe, correlação ponto-bisserial e teste de Mann-Whitney.
    Categóricas: teste qui-quadrado de independência.
    """
    rows = []
    y = df[TARGET]
    for col in NUM_FEATURES:
        a, b = df.loc[y == 1, col], df.loc[y == 0, col]
        r, _ = stats.pointbiserialr(y, df[col])
        _, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append(
            {
                "variavel": col,
                "tipo": "numérica",
                "mediana_churn": a.median(),
                "mediana_ativos": b.median(),
                "correlacao": r,
                "teste": "Mann-Whitney",
                "p_valor": p,
            }
        )
    for col in CAT_FEATURES:
        table = pd.crosstab(df[col], y)
        chi2, p, _, _ = stats.chi2_contingency(table)
        rows.append(
            {
                "variavel": col,
                "tipo": "categórica",
                "mediana_churn": np.nan,
                "mediana_ativos": np.nan,
                "correlacao": np.nan,
                "teste": "Qui-quadrado",
                "p_valor": p,
            }
        )
    out = pd.DataFrame(rows)
    out["significativo_5pct"] = out["p_valor"] < 0.05
    return out.sort_values("p_valor").reset_index(drop=True)


def financial_summary(df: pd.DataFrame) -> dict:
    """Indicadores financeiros observados, com base na mensalidade líquida."""
    churn = df[TARGET] == 1
    receita_total = df["mensalidade_liquida"].sum()
    receita_churn = df.loc[churn, "mensalidade_liquida"].sum()
    return {
        "alunos": int(len(df)),
        "evadidos": int(churn.sum()),
        "taxa_churn": float(churn.mean()),
        "receita_mensal_liquida": float(receita_total),
        "receita_mensal_evadidos": float(receita_churn),
        "pct_receita_evadidos": float(receita_churn / receita_total),
        "ticket_medio_evadidos": float(df.loc[churn, "mensalidade_liquida"].mean()),
        "ticket_medio_ativos": float(df.loc[~churn, "mensalidade_liquida"].mean()),
        "evadidos_bolsa_100": int((churn & (df["bolsa_pct"] == 100)).sum()),
    }
