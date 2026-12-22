| Modelo | ROC-AUC CV (média ± dp) | PR-AUC CV (média ± dp) |
|---|---|---|
| Dummy (baseline) | 0.500 ± 0.000 | 0.129 ± 0.003 |
| Regressão Logística | 0.787 ± 0.047 | 0.473 ± 0.134 |
| Random Forest | 0.791 ± 0.035 | 0.441 ± 0.109 |

| Modelo | Limiar | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Dummy (baseline) | 0.128 | 0.128 | 1.000 | 0.227 | 0.500 | 0.128 | 0.112 | 32 | 218 | 0 | 0 |
| Regressão Logística | 0.243 | 0.406 | 0.406 | 0.406 | 0.780 | 0.387 | 0.096 | 13 | 19 | 19 | 199 |
| Random Forest | 0.303 | 0.480 | 0.375 | 0.421 | 0.769 | 0.433 | 0.094 | 12 | 13 | 20 | 205 |

| Modelo | Precision IC95% | Recall IC95% | F1 IC95% | ROC-AUC IC95% | PR-AUC IC95% |
|---|---|---|---|---|---|
| Dummy (baseline) | 0.088–0.168 | 1.000–1.000 | 0.162–0.288 | 0.500–0.500 | 0.088–0.168 |
| Regressão Logística | 0.233–0.577 | 0.231–0.568 | 0.241–0.543 | 0.688–0.861 | 0.246–0.573 |
| Random Forest | 0.273–0.667 | 0.212–0.550 | 0.250–0.576 | 0.659–0.867 | 0.273–0.609 |

| Variável | Média do |SHAP| (teste) |
|---|---|
| frequencia_pct | 0.3980 |
| pagamentos_atrasados_6m | 0.3941 |
| satisfacao_1a5 | 0.2295 |
| acessos_plataforma_30d | 0.2168 |
| media_notas | 0.1767 |
| curso | 0.1513 |
| mensalidade_bruta | 0.1442 |
| variacao_notas | 0.0982 |
| meses_matriculado | 0.0511 |
| bolsa_pct | 0.0484 |
| mensalidade_liquida | 0.0261 |
