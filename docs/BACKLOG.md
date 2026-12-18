# Backlog do Projeto — Banking CRM: Next Best Offer (NBO)

Mapeamento das etapas `E0–E7` aos critérios de aceite `A1–A10`, dependências e riscos.

| Etapa | Escopo | Critérios | Dependências | Status Atual |
|---|---|---|---|---|
| **E0** | Auditoria de ambiente/repositório, restauração do histórico Git do starter bundle, ADRs iniciais (`ADR-001` a `ADR-003`), perfis `smoke/dev/full`, backlog | A8 (parcial) | Acesso local à pasta do projeto | Em conclusão nesta entrega |
| **E1** | Contratos endurecidos (elegibilidade, labels, ranking determinístico), suíte completa de métricas (MAP@1/3/7, Recall, Precision, NDCG, HitRate, cobertura, abstention, binárias, bootstrap pareado), fixture sintética com todos os edge cases (A3), smoke ponta a ponta, preparação de manifesto/quarantine/idempotência | A1, A2, A3, A4, A6 (local) | Python >=3.10, numpy, pandas, scikit-learn, PyYAML | Em conclusão nesta entrega |
| **E2** | Download autorizado dos dados Kaggle pelo usuário, geração de manifesto SHA-256, ingestão Bronze/Silver/Quarantine em PySpark + Delta Lake em amostra determinística por hash de cliente, auditoria de perdas e teste de idempotência real em Delta | A6 (Delta), A10 (parcial) | **Bloqueio**: aceite de regras + download manual Kaggle (`train_ver2.csv`, `test_ver2.csv`); runtime PySpark/Delta (Databricks ou venv Python 3.12 + Spark) | BLOCKED (aguardando dados + runtime Spark) |
| **E3** | Feature store point-in-time (janelas 1/3/6m, contagem, entradas/saídas, recência, histórico, coocorrência), separação `product_candidates` vs `product_targets`, splits selados, testes anti-leakage e diagnóstico de atrito | A3, A5 | E2 concluída e meses reais validados | NOT RUN |
| **E4** | Experimentos justos: `B0` (popularidade elegível), `B1` (popularidade segmentada), `B2` (Regressão Logística), `C1` (LightGBM), `C2` (XGBoost), `C3` opcional (Ranker); ablações; calibração isolada em `2016-04` (Brier/ECE/reliability); tracking MLflow e congelamento pré-teste | A5, A7 | E3 + bibliotecas `lightgbm`, `xgboost`, `mlflow` | NOT RUN |
| **E5** | Abertura única do teste selado `2016-05`, IC bootstrap pareado por cliente, simulação de orçamento de contatos (1/5/10/20% + proposta A/B), SHAP em amostra estratificada (background treino), scoring sem rótulo para `2016-06` | A5, A7 | E4 congelada + `shap` | NOT RUN |
| **E6** | Databricks Declarative Automation Bundles (`databricks.yml`, `resources/jobs.yml`), SQL de marts, monitoramento mensal (PSI, nullness, cobertura, score drift), exports agregados CSV e artefatos Power BI (modelo estrela, DAX, reconciliação) | A9, A10 | E5 + validação Databricks CLI/workspace (se autorizado) | NOT RUN |
| **E7** | Documentação final (`DATA_CARD`, `MODEL_CARD`, `runbook`, `interview_case` com roteiro de 3 min, diagrama, 3 resultados reais, limitações), revisão de Git/CI e PR final | A8, A9, A10 | E6 + autorização de remoto GitHub privado | NOT RUN |

## Riscos e Mitigações Imediatas
1. **Compatibilidade Python 3.13 + OpenJDK 21 com PySpark 3.5**: mitigado pela ADR-002 (usar Databricks Runtime ou `.venv` dedicado Python 3.12 / Spark 4.0 validado antes do lockfile).
2. **Ausência do dataset Kaggle**: nenhum dado da competição será baixado sem aceite explícito do usuário; E1 usa exclusivamente fixtures sintéticas etiquetadas `SYNTHETIC_SMOKE_ONLY`.
3. **Remoto GitHub não configurado**: `gh` está autenticado (`matheusmmmp`), mas a criação do repositório privado aguarda autorização explícita do usuário.
