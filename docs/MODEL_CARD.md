# Model Card — Banking CRM: Next Best Offer (NBO)

> **Status de Governança**: **CANDIDATO DE PORTFÓLIO — NÃO PROMOVIDO A PRODUÇÃO**. Nenhum modelo treinado em dados sintéticos deve ser promovido ou interpretado como desempenho bancário real.

## 1. Objetivo e Escopo
- **Tarefa**: ranquear até $K=7$ produtos bancários adicionais (`state == 0` no fechamento $t$) por ordem decrescente de propensão de nova aquisição em $t+1$, em execução **batch mensal** (CPU).
- **Unidade de decisão**: par `(customer_id, cutoff_month, product_id)`, grupo de ranking `(customer_id, cutoff_month)`, desempate determinístico por `(score DESC, product_id ASC)`.
- **Separação propensão vs causalidade**: os modelos estimam propensão observacional de aquisição; **não** medem *uplift* causal nem ROI financeiro (faltam grupo de controle, exposição de oferta, margem e custo de canal).

## 2. Família de Modelos Comparados (Mesma População, Candidatos e Seed)
| Código | Descrição | Tratamento de Produto Raro |
|---|---|---|
| `B0` | Popularidade condicional entre elegíveis no treino | Fallback global |
| `B1` | Popularidade por segmento comportamental (faixa de posse × aquisição prévia) | Fallback para `B0` abaixo de `min_segment_support` |
| `B2` | Regressão Logística One-vs-Rest com janelas 1/3/6m, transições, recência e afinidade de coocorrência fitada só no treino | Fallback transparente para `B0` abaixo de `min_positives` |
| `B2_possession` | **Ablação** de `B2` usando apenas posse/recência (sem janelas 1/3/6m e sem coocorrência) | Fallback transparente para `B0` |
| `C1` | LightGBM binário global por par cliente-produto (`product_id` + mesmas features, hiperparâmetros determinísticos) | Fallback para `B0` quando `support_positives == 0` |
| `C2` | XGBoost binário global por par cliente-produto (mesmas features e seed) | Fallback para `B0` quando `support_positives == 0` |
| `C3` | Ranker (`LGBMRanker` / `XGBRanker`) — **opcional, ainda não implementado** (escores de relevância não são probabilidades) | N/A |

## 3. Calibração, Explicabilidade e Congelamento
- **Calibração isolada**: `ProbabilityCalibrator` (Platt scaling `C=1e6` ou Isotonic com mínimo de suporte) ajustado exclusivamente no mês de calibração (`2016-04` no protocolo real; `2015-06` no smoke), avaliado por **Brier score**, **ECE** e *reliability curve*.
- **Freeze criptográfico**: `frozen.json` registra `model_sha256`, `git_commit`, `data_version`, `feature_version` e `champion_candidate`; `evaluate` valida integridade e grava trava atômica `final_opened.json` antes de ler rótulos de teste.
- **Explicabilidade (SHAP)**: `TreeExplainer` com `feature_perturbation="interventional"`, `model_output="raw"` (`raw_margin`) e background estratificado exclusivamente do treino. Valores SHAP são atribuições correlacionais, **nunca causais**.

## 4. Métricas e Monitoramento
- **Primária**: `MAP@7` (convenção oficial mantendo queries sem aquisição no denominador).
- **Secundárias**: `MAP@1/3/7`, `Recall@K` (global e condicional em positivos), `Precision@K` (denominador explícito `k` ou `returned`), `NDCG@K`, `HitRate@K`, cobertura do catálogo, abstention, PR-AUC/ROC-AUC/Brier/ECE, IC bootstrap pareado por cliente e simulação não-causal de orçamento de contatos (1/5/10/20%).
- **Monitoramento pós-deploy**: PSI de scores (bins fixados no treino, `epsilon=1e-6`), drift de missingness, cobertura e flag `label_matured` (1 mês de maturação).

## 5. Usos Vedados
- Oferta real de crédito, seguro ou produto financeiro sem motor de elegibilidade, suitability e consentimento/LGPD.
- Inferência causal ou alegação de ganho incremental/ROI sem experimento A/B controlado (randomização por cliente, holdout, guardrails e análise ITT).
