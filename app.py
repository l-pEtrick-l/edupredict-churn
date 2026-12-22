"""EduPredict — Student Churn Analysis.

Execução:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="EduPredict · Churn Escolar", page_icon="🎓", layout="wide")

from src.ui import ensure_artifacts, get_metrics, inject_css  # noqa: E402

inject_css()
ensure_artifacts()

pages = [
    st.Page("views/visao_executiva.py", title="Visão Executiva", icon=":material/monitoring:", default=True),
    st.Page("views/analise_exploratoria.py", title="Análise Exploratória", icon=":material/query_stats:"),
    st.Page("views/machine_learning.py", title="Machine Learning", icon=":material/model_training:"),
    st.Page("views/simulador.py", title="Simulador Preditivo", icon=":material/tune:"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### 🎓 EduPredict")
    st.caption("Análise preditiva de evasão escolar (churn em 30 dias).")
    m = get_metrics()
    st.markdown(
        f"**Modelo em uso:** {m['models'][m['selected_model']]['label']}  \n"
        f"**Base:** {m['dataset']['rows']} alunos  \n"
        f"**Referência:** {', '.join('/'.join(d.split('-')[::-1]) for d in m['dataset']['reference_dates'])}"
    )
    st.warning(
        "Os dados são **sintéticos**, criados para demonstração. "
        "Resultados não representam nenhuma instituição real.",
        icon=":material/science:",
    )

nav.run()
