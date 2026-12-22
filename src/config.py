"""Configurações centrais do projeto EduPredict."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "churn_escolar.csv"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 5
N_BOOTSTRAP = 1000

# Colunas que NUNCA entram como feature (identificador, data e alvo).
ID_COL = "aluno_id"
DATE_COL = "data_referencia"
TARGET = "churn_proximos_30d"

CAT_FEATURES = ["curso"]
NUM_FEATURES = [
    "meses_matriculado",
    "frequencia_pct",
    "media_notas",
    "variacao_notas",
    "mensalidade_bruta",
    "bolsa_pct",
    "mensalidade_liquida",
    "pagamentos_atrasados_6m",
    "acessos_plataforma_30d",
    "satisfacao_1a5",
]
FEATURES = NUM_FEATURES + CAT_FEATURES

LABELS = {
    "curso": "Curso",
    "meses_matriculado": "Meses matriculado",
    "frequencia_pct": "Frequência (%)",
    "media_notas": "Média de notas",
    "variacao_notas": "Variação de notas",
    "mensalidade_bruta": "Mensalidade bruta (R$)",
    "bolsa_pct": "Bolsa (%)",
    "mensalidade_liquida": "Mensalidade líquida (R$)",
    "pagamentos_atrasados_6m": "Pagamentos atrasados (6m)",
    "acessos_plataforma_30d": "Acessos à plataforma (30d)",
    "satisfacao_1a5": "Satisfação (1–5)",
    TARGET: "Churn (30 dias)",
}

CURSO_LABELS = {
    "Administracao": "Administração",
    "Design": "Design",
    "Idiomas": "Idiomas",
    "Tecnologia": "Tecnologia",
}

MODEL_LABELS = {
    "dummy": "Dummy (baseline)",
    "logreg": "Regressão Logística",
    "rf": "Random Forest",
}
