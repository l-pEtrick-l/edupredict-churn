# 🎓 EduPredict — Student Churn Analysis

Análise preditiva de evasão escolar (churn em 30 dias), do dado bruto ao dashboard de decisão.

> ⚠️ **Os dados são sintéticos.** O arquivo `data/churn_escolar.csv` foi gerado para demonstração e não representa nenhuma instituição real. Os números abaixo são resultados reais *do código sobre esses dados*, não evidência sobre alunos reais.

![Python](https://img.shields.io/badge/Python-3.12-3776AB) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E) ![SHAP](https://img.shields.io/badge/SHAP-0.54-8A2BE2) ![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B)

| Visão Executiva | Machine Learning |
|---|---|
| ![Visão Executiva](docs/screenshots/visao_executiva.png) | ![Machine Learning](docs/screenshots/machine_learning.png) |
| **Análise Exploratória** | **Simulador Preditivo** |
| ![Análise Exploratória](docs/screenshots/analise_exploratoria.png) | ![Simulador](docs/screenshots/simulador.png) |

---

## Sumário

1. [Problema](#problema)
2. [Como executar](#como-executar)
3. [Estrutura do projeto](#estrutura-do-projeto)
4. [Metodologia (CRISP-DM)](#metodologia-crisp-dm)
5. [Resultados](#resultados)
6. [Indicadores financeiros](#indicadores-financeiros)
7. [Intervenções de retenção](#intervenções-de-retenção)
8. [Limitações](#limitações)
9. [Próximos passos](#próximos-passos)

---

## Problema

Uma instituição de ensino quer saber, a cada mês, **quais alunos têm maior chance de evadir nos próximos 30 dias**, quanto isso representa em receita e **onde a equipe deve agir primeiro**. O objetivo do modelo é ordenar a fila de retenção: entregar à equipe mais evasões reais por contato do que uma escolha aleatória.

## Como executar

Testado com Python 3.12 no Windows. Não usa APIs externas, Docker nem banco de dados.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux/macOS
source .venv/bin/activate

pip install -r requirements.txt

# Opcional: treina, avalia e grava os artefatos (≈30 s).
# Se você pular este passo, o dashboard treina sozinho na primeira execução.
python -m src.train

streamlit run app.py
```

O dashboard abre em `http://127.0.0.1:8501`.

## Estrutura do projeto

```
EduPredict/
├── app.py                      # Entrada do Streamlit (navegação das 4 páginas)
├── views/
│   ├── visao_executiva.py      # KPIs, receita em risco, curva de captura, ROI, plano de ação
│   ├── analise_exploratoria.py # Qualidade, testes de associação, churn por faixa, correlações
│   ├── machine_learning.py     # CV, teste com IC, curvas, matriz de confusão, SHAP
│   └── simulador.py            # Perfil "e se", SHAP individual, ações, sensibilidade
├── src/
│   ├── config.py               # Caminhos, colunas, constantes
│   ├── data.py                 # Carga, validação e funções de EDA
│   ├── modeling.py             # Pipelines, métricas, bootstrap, SHAP, scoring out-of-fold
│   ├── interventions.py        # Regras fator → ação de retenção
│   ├── train.py                # Orquestra treino/avaliação e grava artefatos
│   └── ui.py                   # Tema visual, componentes e cache do dashboard
├── data/churn_escolar.csv      # Base sintética (1.000 alunos)
├── models/                     # Modelo treinado (.joblib, gerado)
├── reports/                    # metrics.json, results.md e CSVs de predição (gerados)
├── docs/screenshots/
├── requirements.txt
└── .gitignore
```

---

## Metodologia (CRISP-DM)

### 1. Entendimento do negócio

- **Pergunta:** quem tem maior probabilidade de evadir nos 30 dias após a foto mensal?
- **Uso:** priorizar contatos de retenção com capacidade limitada da equipe.
- **Métrica de negócio:** receita mensal líquida alcançada por contato. Por isso a priorização usa *probabilidade × mensalidade líquida*.
- **Erro mais caro:** depende do custo da ação. Um falso negativo perde a mensalidade; um falso positivo gasta um contato. O limiar foi escolhido pelo F1 e pode ser ajustado quando o custo real da intervenção for conhecido.

### 2. Entendimento dos dados

| Item | Valor |
|---|---|
| Linhas | 1.000 alunos (1 linha por aluno) |
| Colunas | 14 (11 features, ID, data e alvo) |
| Data de referência | uma única foto: 31/10/2026 |
| Valores ausentes / duplicados | 0 / 0 |
| Alvo `churn_proximos_30d` | 129 evasões (**12,9%**), classes desbalanceadas |
| Consistência | `mensalidade_liquida = mensalidade_bruta × (1 − bolsa_pct/100)` em todas as linhas |

**Associação univariada com o churn** (Mann-Whitney para numéricas, qui-quadrado para curso):

| Variável | Mediana (evadiu) | Mediana (permaneceu) | Correlação | p < 0,05 |
|---|---|---|---|---|
| Frequência (%) | 71,5 | 86,4 | −0,339 | sim |
| Acessos à plataforma (30d) | 17 | 23 | −0,277 | sim |
| Pagamentos atrasados (6m) | 1 | 0 | +0,306 | sim |
| Satisfação (1–5) | 3 | 4 | −0,271 | sim |
| Média de notas | 6,59 | 7,51 | −0,259 | sim |
| Variação de notas | −0,40 | 0,04 | −0,180 | sim |
| Mensalidade bruta, meses matriculado, curso, mensalidade líquida, bolsa | — | — | entre −0,035 e −0,006 | não |

**Taxa de churn por faixa** (dados observados):

| Fator | Faixa de maior churn | Faixa de menor churn |
|---|---|---|
| Frequência | ≤ 60%: **48,4%** (31 de 64) | 90–100%: **4,0%** (15 de 373) |
| Pagamentos atrasados | 3 ou mais: **44,6%** (25 de 56) | nenhum: **6,8%** (36 de 533) |
| Satisfação | nota 1–2: **44,3%** (27 de 61) | nota 5: **4,8%** (16 de 331) |
| Acessos à plataforma | 0–10: **32,0%** (31 de 97) | 31 ou mais: **1,9%** (3 de 159) |
| Média de notas | ≤ 6: **32,5%** (38 de 117) | 8–10: **4,9%** (15 de 308) |
| Curso | Administração: 14,7% | Tecnologia: 11,2% (diferença **não** significativa, p = 0,54) |

> Essas são **associações**. Elas não provam que baixa frequência *causa* evasão; os dois podem ter uma causa comum (ex.: problema financeiro ou pessoal).

### 3. Preparação dos dados

- **Features:** as 11 colunas restantes. `aluno_id`, `data_referencia` e o alvo ficam fora.
- **Divisão:** treino/teste estratificado 75/25 (`random_state=42`): 750 alunos (97 evasões) e 250 alunos (32 evasões).
- **Pipeline do Scikit-learn:** `ColumnTransformer` com imputação por mediana + `StandardScaler` nas numéricas e imputação + `OneHotEncoder(handle_unknown="ignore")` em `curso`. Não há ausentes hoje; a imputação protege o uso futuro.
- **Sem data leakage:** todo o pré-processamento vive dentro do `Pipeline`, então é ajustado só no treino de cada fold. O teste é usado uma vez, no fim. Limiar e seleção de modelo usam apenas o treino.

### 4. Modelagem

| Modelo | Configuração | Papel |
|---|---|---|
| `DummyClassifier(strategy="prior")` | probabilidade constante = taxa de churn | baseline: o mínimo a superar |
| `LogisticRegression(alpha=1.0)` | regularização L2 padrão | modelo linear, interpretável |
| `RandomForestClassifier` | 300 árvores, `min_samples_leaf=5` | captura não linearidades e interações |

- **Validação:** `StratifiedKFold` de 5 folds no treino.
- **Critério de seleção:** maior **PR-AUC** médio na CV. Com 12,9% de positivos, a PR-AUC mostra melhor que a ROC-AUC se o modelo acerta *os poucos* evadidos.
- **Desbalanceamento:** sem `class_weight`, para não distorcer as probabilidades (elas viram R$ na Visão Executiva). O desbalanceamento é tratado pelo **limiar de decisão**: o que maximiza o F1 nas predições *out-of-fold* do treino.

### 5. Avaliação

Ver [Resultados](#resultados). Além das métricas pedidas, o projeto reporta **IC 95% por bootstrap** (1.000 reamostragens do teste) e o **Brier score** (calibração).

### 6. Implantação (dashboard)

Streamlit + Plotly, em português, com quatro páginas:

| Página | O que responde |
|---|---|
| **Visão Executiva** | Quanto a evasão custa, receita esperada em risco, níveis de risco, curva de captura de receita, simulação de ROI com premissas editáveis, plano de ação e fila de priorização |
| **Análise Exploratória** | Qualidade dos dados, testes de associação, churn por faixa com IC 95% (Wilson), explorador de variáveis e correlações |
| **Machine Learning** | CV e teste dos 3 modelos, IC 95%, curvas ROC e PR, matriz de confusão com limiar interativo, SHAP global (importância e beeswarm) e individual |
| **Simulador Preditivo** | Perfil "e se" (ou um aluno da base), probabilidade, SHAP do perfil, ações sugeridas e sensibilidade do modelo a cada variável |

Para pontuar a **base inteira** na Visão Executiva, as probabilidades e os SHAP vêm de **validação cruzada out-of-fold**: cada aluno é pontuado por um modelo que não o viu no treino. O Simulador usa o modelo final, o mesmo avaliado no teste.

---

## Resultados

Gerados por `python -m src.train` (ver `reports/metrics.json` e `reports/results.md`).

### Validação cruzada (treino, 5 folds)

| Modelo | ROC-AUC (média ± dp) | PR-AUC (média ± dp) |
|---|---|---|
| Dummy (baseline) | 0,500 ± 0,000 | 0,129 ± 0,003 |
| **Regressão Logística** ✅ | 0,787 ± 0,047 | **0,473 ± 0,134** |
| Random Forest | 0,791 ± 0,035 | 0,441 ± 0,109 |

### Conjunto de teste (250 alunos, 32 evasões)

| Modelo | Limiar | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|
| Dummy (baseline) | 0,128 | 0,128 | 1,000 | 0,227 | 0,500 | 0,128 | 0,112 |
| **Regressão Logística** | 0,243 | 0,406 | 0,406 | 0,406 | 0,780 | 0,387 | 0,096 |
| Random Forest | 0,303 | 0,480 | 0,375 | 0,421 | 0,769 | 0,433 | 0,094 |

**IC 95% (bootstrap):**

| Modelo | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Dummy (baseline) | 0,09–0,17 | 1,00–1,00 | 0,16–0,29 | 0,50–0,50 | 0,09–0,17 |
| Regressão Logística | 0,23–0,58 | 0,23–0,57 | 0,24–0,54 | 0,69–0,86 | 0,25–0,57 |
| Random Forest | 0,27–0,67 | 0,21–0,55 | 0,25–0,58 | 0,66–0,87 | 0,27–0,61 |

**Matriz de confusão — Regressão Logística (limiar 0,243):**

|  | Previsto: permanece | Previsto: evade |
|---|---|---|
| **Real: permaneceu** | VN = 199 | FP = 19 |
| **Real: evadiu** | FN = 19 | VP = 13 |

**Leitura:**

- O modelo sinaliza 32 de 250 alunos e acerta 13 evasões. Com 32 contatos aleatórios, a taxa de 12,8% do teste daria cerca de 4 evasões.
- **Por que Regressão Logística?** Ela venceu no critério definido antes de olhar o teste (PR-AUC na CV). No teste, a Random Forest teve PR-AUC um pouco maior, mas os ICs se sobrepõem quase por inteiro: **a diferença não é conclusiva** com 32 evasões. Com desempenho equivalente, o modelo mais simples, estável e explicável é preferível.
- **Calibração:** na base inteira (out-of-fold), a soma das probabilidades dá 129,7 evasões esperadas contra 129 observadas. Isso sustenta usar a probabilidade em R$.

### Explicabilidade (SHAP)

`LinearExplainer` sobre o pipeline da Regressão Logística, em log-odds. As colunas one-hot de curso foram somadas em "Curso".

| Variável | Média do \|SHAP\| (teste) |
|---|---|
| Frequência (%) | 0,398 |
| Pagamentos atrasados (6m) | 0,394 |
| Satisfação (1–5) | 0,230 |
| Acessos à plataforma (30d) | 0,217 |
| Média de notas | 0,177 |
| Curso | 0,151 |
| Mensalidade bruta | 0,144 |
| Variação de notas | 0,098 |
| Meses matriculado | 0,051 |
| Bolsa (%) | 0,048 |
| Mensalidade líquida | 0,026 |

O ranking do SHAP bate com a EDA nos quatro fatores principais. **Curso e mensalidade bruta** recebem algum peso no modelo, embora não tenham associação significativa sozinhos. Isso pode ser ruído ou efeito condicional; vale testar a remoção dentro da CV. O SHAP individual aparece nas páginas Machine Learning e Simulador.

> O SHAP explica **o modelo**, não o mundo. "Frequência pesa muito para o modelo" não significa "subir a frequência reduz a evasão".

---

## Indicadores financeiros

Todos usam a **mensalidade líquida** (o que o aluno de fato paga).

| Indicador | Valor | Fonte |
|---|---|---|
| Receita líquida mensal da base | R$ 732.850 | observado |
| Receita mensal dos alunos que evadiram | R$ 93.700 (12,8% da receita) | observado |
| Ticket médio: evadidos × ativos | R$ 726,36 × R$ 733,81 | observado |
| Receita esperada em risco (Σ prob. × mensalidade) | R$ 94.368 | modelo, out-of-fold |
| Alunos em risco alto (prob. ≥ 0,243) | 153 alunos, R$ 112.525/mês; 64 deles evadiram | modelo, out-of-fold |
| Contatar os 20% com maior receita esperada (200 alunos) | alcança **64,8%** da receita perdida (R$ 60.738/mês; 72 de 129 evasões) | modelo, out-of-fold |

A evasão não se concentra nos alunos que pagam mais (tickets quase iguais). Por isso, ordenar por *receita esperada* ajuda: com os mesmos 200 contatos, alcança 64,8% da receita perdida, contra 60,6% ao ordenar só pela probabilidade.

A página Visão Executiva traz uma **simulação de ROI**. Custo por contato, taxa de sucesso da intervenção e meses preservados são **premissas editáveis**, não resultados. Os valores padrão servem só para ilustrar.

## Intervenções de retenção

Cada aluno recebe a ação ligada ao fator que **mais eleva o seu risco** (maior SHAP positivo):

| Fator | Ação sugerida | Responsável |
|---|---|---|
| Frequência baixa | Recuperação de frequência: contato do coordenador e plano para repor faltas | Coordenação acadêmica |
| Pagamentos atrasados | Negociação financeira: parcelamento ou novo vencimento | Financeiro |
| Satisfação baixa | Escuta ativa: conversa individual | Relacionamento |
| Poucos acessos | Reengajamento digital: trilha guiada e lembretes | Sucesso do aluno |
| Notas baixas / em queda | Reforço acadêmico ou tutoria preventiva | Coordenação acadêmica |
| Pouco tempo de casa | Acolhimento e mentoria de veteranos | Sucesso do aluno |

Essas ações são **hipóteses**. Antes de virarem política, devem ser testadas com **grupo de controle** (teste A/B) para medir o efeito real. O modelo diz *quem* priorizar; o experimento diz *o que funciona*.

---

## Limitações

- **Dados sintéticos:** os padrões podem ser mais limpos que os reais. O desempenho não se transfere para uma instituição real.
- **Amostra pequena:** 129 evasões no total e 32 no teste. Os ICs são largos (Recall da Regressão Logística: 23%–57%).
- **Uma única foto mensal:** não dá para validar no tempo (treinar no passado, testar no futuro), nem medir drift ou sazonalidade.
- **Correlação, não causalidade:** EDA, coeficientes e SHAP mostram associações. O efeito de uma ação só se mede com experimento.
- **Variáveis redundantes:** mensalidade líquida deriva de bruta e bolsa. Isso não é vazamento, mas divide o peso entre as três e complica a leitura individual.
- **Hiperparâmetros fixos:** escolhidos por bom senso, sem busca extensa, para evitar sobreajuste à CV com poucos positivos.
- **Limiar por F1:** trata FP e FN com o mesmo peso. Com custos reais, o limiar deve ser recalculado.
- **Equidade:** o projeto não avalia viés entre grupos (ex.: bolsistas). Isso é obrigatório antes de uso real.

## Próximos passos

1. Reunir várias fotos mensais e validar no tempo (*out-of-time*).
2. Definir o limiar pelo custo real de FP e FN.
3. Testar a remoção de curso e das variáveis de preço dentro da CV.
4. Rodar um piloto de retenção com grupo de controle.
5. Monitorar calibração, drift e equidade a cada ciclo.

---

*Projeto de demonstração para portfólio. Dados sintéticos.*
