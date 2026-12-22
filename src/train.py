"""Treina, avalia e salva os artefatos do EduPredict.

Uso:  python -m src.train
"""
from __future__ import annotations

import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.model_selection import cross_val_predict, cross_validate, train_test_split

from src.config import (
    FEATURES,
    ID_COL,
    MODEL_LABELS,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET,
    TEST_SIZE,
)
from src.data import financial_summary, load_data, univariate_tests
from src.modeling import (
    best_f1_threshold,
    bootstrap_ci,
    build_models,
    classification_metrics,
    explain,
    make_cv,
    make_explainer,
    out_of_fold_scores,
    shap_unit,
)

MODEL_PATH = MODELS_DIR / "edupredict_model.joblib"
METRICS_PATH = REPORTS_DIR / "metrics.json"
TEST_PRED_PATH = REPORTS_DIR / "test_predictions.csv"
SHAP_TEST_PATH = REPORTS_DIR / "shap_test.csv"
BASE_SCORED_PATH = REPORTS_DIR / "base_scored.csv"
RESULTS_MD_PATH = REPORTS_DIR / "results.md"


def _fmt(v: float, d: int = 3) -> str:
    return f"{v:.{d}f}"


def run() -> dict:
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df = load_data()
    X, y = df[FEATURES], df[TARGET]  # id, data e alvo ficam fora das features
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    cv = make_cv()

    results, test_proba, fitted = {}, {}, {}
    for name, pipe in build_models().items():
        # 1) Validação cruzada só no treino (seleção de modelo e de limiar)
        cvr = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
        oof = cross_val_predict(pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
        thr = best_f1_threshold(y_tr, oof)
        # 2) Ajuste final no treino e avaliação única no teste
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        test_proba[name], fitted[name] = proba, pipe
        results[name] = {
            "label": MODEL_LABELS[name],
            "threshold": thr,
            "cv": {
                "roc_auc_mean": float(cvr["test_roc_auc"].mean()),
                "roc_auc_std": float(cvr["test_roc_auc"].std()),
                "pr_auc_mean": float(cvr["test_pr_auc"].mean()),
                "pr_auc_std": float(cvr["test_pr_auc"].std()),
            },
            "oof_train": classification_metrics(y_tr, oof, thr),
            "test": classification_metrics(y_te, proba, thr),
            "test_ci95": bootstrap_ci(y_te, proba, thr),
        }

    # Seleção pelo PR-AUC médio da validação cruzada (o teste não é usado para escolher)
    candidates = [n for n in results if n != "dummy"]
    selected = max(candidates, key=lambda n: results[n]["cv"]["pr_auc_mean"])
    best = fitted[selected]

    # SHAP do modelo selecionado no conjunto de teste
    explainer = make_explainer(best, X_tr)
    shap_te, base_te = explain(explainer, best, X_te)

    # Pontuação out-of-fold da base inteira (Visão Executiva)
    base_scored = out_of_fold_scores(build_models()[selected], X, y)

    # ------------------------------ artefatos ------------------------------ #
    joblib.dump(
        {
            "pipeline": best,
            "model_name": selected,
            "model_label": MODEL_LABELS[selected],
            "threshold": results[selected]["threshold"],
            "prevalence_train": float(y_tr.mean()),
            "background": X_tr,
            "shap_unit": shap_unit(best),
            "features": FEATURES,
        },
        MODEL_PATH,
    )

    ids_te = df.loc[X_te.index, ID_COL]
    pd.DataFrame(
        {ID_COL: ids_te, "y_true": y_te, **{f"proba_{n}": p for n, p in test_proba.items()}}
    ).to_csv(TEST_PRED_PATH, index=False)
    shap_te.assign(**{ID_COL: ids_te, "base_value": base_te}).to_csv(SHAP_TEST_PATH, index=False)
    base_scored.insert(0, ID_COL, df[ID_COL])
    base_scored.to_csv(BASE_SCORED_PATH, index=False)

    metrics = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "versions": {"scikit-learn": sklearn.__version__, "shap": shap.__version__, "pandas": pd.__version__},
        "dataset": {
            "rows": int(len(df)),
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_te)),
            "train_positives": int(y_tr.sum()),
            "test_positives": int(y_te.sum()),
            "prevalence": float(y.mean()),
            "reference_dates": sorted(df["data_referencia"].dt.strftime("%Y-%m-%d").unique().tolist()),
            "features": FEATURES,
        },
        "selected_model": selected,
        "selection_rule": "maior PR-AUC médio na validação cruzada estratificada (5 folds) do treino",
        "threshold_rule": "limiar que maximiza o F1 nas predições out-of-fold do treino",
        "models": results,
        "financial_observed": financial_summary(df),
        "univariate_tests": univariate_tests(df).replace({np.nan: None}).to_dict(orient="records"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    RESULTS_MD_PATH.write_text(results_markdown(metrics, shap_te), encoding="utf-8")
    return metrics


def results_markdown(m: dict, shap_te: pd.DataFrame) -> str:
    """Tabelas prontas para o README, geradas a partir dos resultados reais."""
    lines = [
        "| Modelo | ROC-AUC CV (média ± dp) | PR-AUC CV (média ± dp) |",
        "|---|---|---|",
    ]
    for r in m["models"].values():
        c = r["cv"]
        lines.append(
            f"| {r['label']} | {_fmt(c['roc_auc_mean'])} ± {_fmt(c['roc_auc_std'])} "
            f"| {_fmt(c['pr_auc_mean'])} ± {_fmt(c['pr_auc_std'])} |"
        )
    lines += [
        "",
        "| Modelo | Limiar | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TP | FP | FN | TN |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in m["models"].values():
        t = r["test"]
        lines.append(
            f"| {r['label']} | {_fmt(r['threshold'])} | {_fmt(t['precision'])} | {_fmt(t['recall'])} "
            f"| {_fmt(t['f1'])} | {_fmt(t['roc_auc'])} | {_fmt(t['pr_auc'])} | {_fmt(t['brier'])} "
            f"| {t['tp']} | {t['fp']} | {t['fn']} | {t['tn']} |"
        )
    lines += ["", "| Modelo | Precision IC95% | Recall IC95% | F1 IC95% | ROC-AUC IC95% | PR-AUC IC95% |", "|---|---|---|---|---|---|"]
    for r in m["models"].values():
        ci = r["test_ci95"]
        cells = [f"{_fmt(ci[k][0])}–{_fmt(ci[k][1])}" for k in ["precision", "recall", "f1", "roc_auc", "pr_auc"]]
        lines.append(f"| {r['label']} | " + " | ".join(cells) + " |")
    imp = shap_te.abs().mean().sort_values(ascending=False)
    lines += ["", "| Variável | Média do |SHAP| (teste) |", "|---|---|"]
    lines += [f"| {k} | {_fmt(v, 4)} |" for k, v in imp.items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    out = run()
    sel = out["selected_model"]
    print(f"Modelo selecionado: {out['models'][sel]['label']}")
    print(RESULTS_MD_PATH.read_text(encoding="utf-8"))
