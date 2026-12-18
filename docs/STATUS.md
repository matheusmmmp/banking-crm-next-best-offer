# Status do Projeto — 18/12/2026

| Etapa | Critério | Status | Evidência / Motivo |
|---|---|---|---|
| **E0** Auditoria de repo, ambiente e Git local | A8 (parcial) | **PASS** | Histórico do starter (`4d44ac8`) restaurado em `main` via `banking-crm-next-best-offer.bundle`; branch `feat/e0-e1-foundation-contracts` criada; ADRs (`ADR-001` a `ADR-003`), `docs/BACKLOG.md` e `configs/{smoke,dev,full}.yml` criados e validados. |
| **E1** Contratos, ranking determinístico e métricas | A2, A4 | **PASS** | `PYTHONPATH=src python -m unittest discover -s tests -v` — 25 testes OK (`4.119s`), cobrindo MAP@1/3/7 manual, empates, duplicados, 0 candidatos, Recall/Precision/NDCG/HitRate, cobertura, abstention, binárias com produto raro, bootstrap pareado e simulação de orçamento não-causal. |
| **E1** Fixture sintética com edge cases e anti-leakage | A3 | **PASS** | `tests/temporal/test_anti_leakage_and_edge_cases.py` OK: aquisição, zero aquisição, lacuna mensal, ausência de follow-up, estado `NULL`, 0 candidatos, coorte `new_customer` e invariância total ao adicionar dados futuros. |
| **E1** Smoke ponta a ponta sintético | A1 | **PASS** | `PYTHONPATH=src python -m nbo.smoke --out outputs/smoke` OK (`data_kind=SYNTHETIC_SMOKE_ONLY`, `execution_engine=local_pandas_fallback`); 270 consultas sintéticas observáveis (`2015-07`), artefatos gerados em `outputs/smoke/` (gitignored). |
| **E2-prep** Manifesto SHA-256, quarantine e idempotência local | A6 (local) | **PASS** | `tests/unit/test_ingest_manifest_and_idempotency.py` OK + `scripts/generate_manifest.py` + DDLs de referência `sql/{bronze,silver}/ddl_*.sql`. **Aviso**: execução estritamente `local_pandas_fallback`, **NÃO** constitui evidência de Spark/Delta real. |
| **E2** Download Kaggle + ingestão Spark/Delta real | A6 (Delta) | **BLOCKED** | Dataset Santander (`train_ver2.csv`, `test_ver2.csv`) ausente (requer aceite de regras e download manual pelo usuário em `data/raw/`); `pyspark`, `delta-spark`, `pyarrow` e `databricks` CLI não instalados localmente. |
| **E3** Feature engineering point-in-time completa (1/3/6m, coocorrência) | A3, A5 | **NOT RUN** | Apenas feature builder point-in-time básico (`pit_basic_v1`) implementado na E1; engenharia completa aguarda E2 com meses reais validados. |
| **E4** Baselines B0/B1/B2 + C1/C2/C3 + calibração + MLflow | A5, A7 | **NOT RUN** | `lightgbm`, `xgboost`, `mlflow` não instalados; aguarda E3 e dados reais. |
| **E5** Teste final selado (`2016-05`), SHAP e scoring `2016-06` | A5, A7 | **NOT RUN** | `shap` não instalado; teste final permanece selado (`test_sealed: true`). |
| **E6** Databricks DAB/jobs, monitoramento e Power BI agregado | A9, A10 | **NOT RUN** | Sem sessão/CLI Databricks autenticada; Power BI Desktop é externo e ainda sem CSVs reais da competição. |
| **E7** Documentação final, entrevista e CI remoto no GitHub | A8 | **BLOCKED** | `gh` CLI autenticado como `matheusmmmp`, porém remoto GitHub privado ainda não configurado (aguarda autorização explícita do usuário para criar repositório privado e fazer push). |

## Limitações e Transparência
- **Resultados do smoke são exclusivamente sintéticos (`SYNTHETIC_SMOKE_ONLY`)** sobre 8 produtos fictícios e execução `local_pandas_fallback`. Não representam desempenho em dados do Santander nem de qualquer banco real.
- **Nenhuma execução em Databricks, Spark, Delta Lake, MLflow ou Power BI Desktop ocorreu até esta data.**

## Ambiente Local Verificado (18/12/2026)
- **OS**: Windows
- **Python**: `3.13.0` (`C:\Users\mathe\AppData\Local\Programs\Python\Python313\python.exe`)
- **Java**: `OpenJDK 21.0.8 LTS` (Temurin)
- **Git**: `2.45.1.windows.1` | **GitHub CLI (`gh`)**: instalado e autenticado (`matheusmmmp`) | **Databricks CLI**: não encontrado
- **Bibliotecas verificadas**: `numpy 2.2.2`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `PyYAML 6.0.2`, `pytest 9.2.0`
- **Ausentes (opcionais para E2–E5)**: `pyspark`, `delta-spark`, `pyarrow`, `lightgbm`, `xgboost`, `shap`, `mlflow`, `ruff`
- **Atenção de compatibilidade (ver ADR-002)**: Python 3.13 + Java 21 requerem Spark 4.0+ / Delta 4.x ou ambiente dedicado Python 3.11/3.12 + Java 17 (ou Databricks Runtime serverless) antes de travar lockfile.
