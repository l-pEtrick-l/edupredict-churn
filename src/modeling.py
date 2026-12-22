"""Pipelines, avaliação e explicabilidade (SHAP) do EduPredict."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import CAT_FEATURES, CV_FOLDS, FEATURES, N_BOOTSTRAP, NUM_FEATURES, RANDOM_STATE


# --------------------------------------------------------------------------- #
# Pipelines
# --------------------------------------------------------------------------- #
def build_preprocessor(scale: bool) -> ColumnTransformer:
    """Imputação + (padronização) para numéricas e one-hot para categóricas.

    Tudo fica dentro do Pipeline: em cada fold da validação cruzada o
    pré-processamento é ajustado apenas nos dados de treino daquele fold.
    """
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [("num", Pipeline(num_steps), NUM_FEATURES), ("cat", cat, CAT_FEATURES)],
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, Pipeline]:
    """Três candidatos. Sem class_weight para preservar a calibração das
    probabilidades; o desbalanceamento é tratado pelo limiar de decisão."""
    return {
        "dummy": Pipeline(
            [("prep", build_preprocessor(scale=True)), ("model", DummyClassifier(strategy="prior"))]
        ),
        "logreg": Pipeline(
            [("prep", build_preprocessor(scale=True)), ("model", LogisticRegression(alpha=1.0, max_iter=2000))]
        ),
        "rf": Pipeline(
            [
                ("prep", build_preprocessor(scale=False)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def make_cv() -> StratifiedKFold:
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------- #
# Métricas
# --------------------------------------------------------------------------- #
def classification_metrics(y_true, proba, threshold: float) -> dict:
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    pred = (proba >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "brier": float(brier_score_loss(y, proba)),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def best_f1_threshold(y_true, proba) -> float:
    """Limiar que maximiza o F1. Deve ser chamado só com dados de treino (OOF)."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)[:-1]
    return float(t[int(np.argmax(f1))])


def bootstrap_ci(y_true, proba, threshold: float, n: int = N_BOOTSTRAP) -> dict:
    """IC 95% por bootstrap no conjunto de teste (incerteza da amostra pequena)."""
    rng = np.random.default_rng(RANDOM_STATE)
    y = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    keys = ["precision", "recall", "f1", "roc_auc", "pr_auc"]
    samples = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        m = classification_metrics(y[idx], proba[idx], threshold)
        for k in keys:
            samples[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in samples.items()}


# --------------------------------------------------------------------------- #
# SHAP
# --------------------------------------------------------------------------- #
def shap_unit(pipe: Pipeline) -> str:
    return "log-odds" if isinstance(pipe.named_steps["model"], LogisticRegression) else "probabilidade"


def make_explainer(pipe: Pipeline, X_background: pd.DataFrame, max_background: int = 100):
    """Explainer adequado ao modelo: Linear (log-odds) ou Tree (probabilidade)."""
    model = pipe.named_steps["model"]
    bg = X_background.sample(min(max_background, len(X_background)), random_state=RANDOM_STATE)
    bg_t = pipe.named_steps["prep"].transform(bg)
    if isinstance(model, LogisticRegression):
        return shap.LinearExplainer(model, bg_t)
    if isinstance(model, RandomForestClassifier):
        return shap.TreeExplainer(model, data=bg_t, model_output="probability")
    raise TypeError(f"Modelo sem explainer configurado: {type(model).__name__}")


def explain(explainer, pipe: Pipeline, X: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Valores SHAP por variável original (one-hot de curso somado em 'curso')."""
    prep = pipe.named_steps["prep"]
    sv = explainer(prep.transform(X))
    values = np.asarray(sv.values)
    base = np.asarray(sv.base_values)
    if values.ndim == 3:  # classificadores com saída por classe
        values = values[:, :, 1]
    if base.ndim == 2:
        base = base[:, 1]
    base = np.broadcast_to(base, (len(X),)).astype(float)
    names = prep.get_feature_names_out()
    raw = pd.DataFrame(values, columns=names, index=X.index)
    groups = ["curso" if n.startswith("curso_") else n for n in names]
    agg = raw.T.groupby(groups).sum().T
    return agg[FEATURES], base


# --------------------------------------------------------------------------- #
# Pontuação out-of-fold da base inteira
# --------------------------------------------------------------------------- #
def out_of_fold_scores(template: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Probabilidade e SHAP de cada aluno vindos de um modelo que não o viu.

    Usado na Visão Executiva para pontuar a base inteira sem viés de treino.
    """
    proba = pd.Series(np.nan, index=X.index)
    parts = []
    for tr, va in make_cv().split(X, y):
        pipe = clone(template).fit(X.iloc[tr], y.iloc[tr])
        proba.iloc[va] = pipe.predict_proba(X.iloc[va])[:, 1]
        sv, _ = explain(make_explainer(pipe, X.iloc[tr]), pipe, X.iloc[va])
        parts.append(sv)
    shap_df = pd.concat(parts).loc[X.index].add_prefix("shap_")
    return pd.concat([proba.rename("prob_churn"), shap_df], axis=1)
