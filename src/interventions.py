"""Sugestões de intervenção a partir dos fatores que mais elevam o risco.

As ações são hipóteses de negócio ligadas a fatores ASSOCIADOS ao churn.
O modelo não prova causalidade: o efeito de cada ação precisa ser medido
(ex.: teste A/B com grupo de controle) antes de virar política.
"""
from __future__ import annotations

import pandas as pd

# fator -> (ação curta, detalhe, área responsável)
ACTIONS = {
    "frequencia_pct": ("Recuperação de frequência", "Contato do coordenador e plano para repor faltas", "Coordenação acadêmica"),
    "pagamentos_atrasados_6m": ("Negociação financeira", "Parcelamento da dívida ou novo dia de vencimento", "Financeiro"),
    "acessos_plataforma_30d": ("Reengajamento digital", "Trilha guiada e lembretes na plataforma", "Sucesso do aluno"),
    "satisfacao_1a5": ("Escuta ativa", "Conversa individual sobre a experiência do aluno", "Relacionamento"),
    "media_notas": ("Reforço acadêmico", "Monitoria ou tutoria nas disciplinas críticas", "Coordenação acadêmica"),
    "variacao_notas": ("Tutoria preventiva", "Acompanhamento após queda recente de notas", "Coordenação acadêmica"),
    "meses_matriculado": ("Acolhimento", "Programa de boas-vindas e mentoria de veteranos", "Sucesso do aluno"),
    "mensalidade_bruta": ("Revisão de preço", "Avaliar bolsa ou desconto, validando o custo", "Financeiro"),
    "mensalidade_liquida": ("Revisão de preço", "Avaliar bolsa ou desconto, validando o custo", "Financeiro"),
    "bolsa_pct": ("Revisão de bolsa", "Revisar condições da bolsa e comunicar benefícios", "Financeiro"),
    "curso": ("Revisão do curso", "Revisar a experiência do curso com a coordenação", "Coordenação acadêmica"),
}


def risk_tier(prob: float, threshold: float, prevalence: float) -> str:
    """Alto: acima do limiar do modelo. Médio: acima da taxa média. Baixo: o resto."""
    low_cut = min(prevalence, threshold)
    if prob >= threshold:
        return "Alto"
    if prob >= low_cut:
        return "Médio"
    return "Baixo"


def suggest(shap_row: pd.Series, top_n: int = 3) -> list[dict]:
    """Ações para os fatores com maior contribuição POSITIVA para o risco."""
    drivers = shap_row[shap_row > 0].sort_values(ascending=False)
    out, seen = [], set()
    for feature, contrib in drivers.items():
        action, detail, owner = ACTIONS[feature]
        if action in seen:
            continue
        seen.add(action)
        out.append({"fator": feature, "contribuicao": float(contrib), "acao": action, "detalhe": detail,
                    "responsavel": owner})
        if len(out) == top_n:
            break
    return out
