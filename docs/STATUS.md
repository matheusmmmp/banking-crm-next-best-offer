# Status do Projeto — 18/12/2026

| Etapa | Critério | Status | Evidência / Motivo |
|---|---|---|---|
| **E0** Auditoria de repo, ambiente e Git local | A8 (parcial) | **PASS** | Histórico do starter (`4d44ac8`) restaurado em `main`; ADRs (`ADR-001` a `ADR-003`), `docs/BACKLOG.md` e `configs/{smoke,dev,full}.yml` validados. |
| **E1** Contratos, ranking determinístico, métricas e anti-leakage | A1, A2, A3, A4 | **PASS** | `python -m unittest discover -s tests -v` — **33 testes OK (`5.745s`)** e `python -m nbo.smoke --out outputs/smoke` OK (`SYNTHETIC_SMOKE_ONLY`, `local_pandas_fallback`). |
| **E2-prep** Manifesto SHA-256, quarantine e idempotência local | A6 (local) | **PASS** | `scripts/generate_manifest.py`, `src/nbo/ingest.py`, `sql/{bronze,silver}/ddl_*.sql` e testes locais passando. **Não** é evidência de Spark/Delta real. |
| **E2** Download Kaggle + ingestão Spark/Delta real | A6 (Delta) | **BLOCKED** | `data/raw/` ausente (aguarda aceite de regras e download manual de `train_ver2.csv` / `test_ver2.csv` pelo usuário); `pyspark`, `delta-spark` e `databricks` CLI não instalados. |
| **E3 (local)** Features PIT completas (1/3/6m, transições, recência, coocorrência) + splits selados | A3, A5 (local) | **PASS** | `src/nbo/features.py` (`pit_windows_v2`), `src/nbo/labels.py` (folds expansivos + guarda `SealedTestViolationError`) validados em fixture sintética. **Execução em dados Santander: NOT RUN.** |
| **E4 (local)** Baselines B0/B1/B2-OvR, calibração isolada e scoring batch | A5, A7 (local) | **PASS** | `src/nbo/baselines.py` (B0, B1, B2-OvR com fallback transparente para produtos raros, `ProbabilityCalibrator`) e `src/nbo/score.py` (inclui scoring sem rótulo) validados no smoke sintético. **C1/C2/C3 e MLflow: BLOCKED** (`lightgbm`, `xgboost`, `mlflow` não instalados). |
| **E5** Teste final selado (`2016-05`), SHAP e scoring `2016-06` real | A5, A7 | **NOT RUN** | `shap` não instalado; dataset Santander ausente; teste final permanece selado (`test_sealed: true`). |
| **E6 (local)** Monitoramento PSI + Export Power BI estrela + DAX reconciliado | A9 (local) | **PASS** | `src/nbo/monitoring.py`, `src/nbo/export.py`, `powerbi/measures.dax`, `powerbi/model.md` e `tests/unit/test_powerbi_reconciliation.py` OK (reconciliação DAX vs Python até 12 casas + bloqueio de IDs reais). **Databricks DAB/jobs (A10) e `.pbix` Desktop: NOT RUN.** |
| **E7 (prep)** Runbook operacional e guia de entrevista de portfólio | A7, A8 (parcial) | **PASS** | `docs/runbook.md` e `docs/interview_case.md` criados. **GitHub remoto/CI remoto: BLOCKED** (aguarda autorização explícita para criar remoto privado via `gh`). |

## Limitações e Transparência
- **Todos os resultados executados até o momento são exclusivamente sintéticos (`SYNTHETIC_SMOKE_ONLY`)** sobre 8 produtos fictícios e execução `local_pandas_fallback`. Não representam desempenho na competição Santander nem em clientes reais.
- **Nenhuma execução em Databricks, Apache Spark, Delta Lake, LightGBM, XGBoost, MLflow, SHAP ou Power BI Desktop ocorreu até esta data.**

## Ambiente Local Verificado (18/12/2026)
- **OS**: Windows | **Python**: `3.13.0` | **Java**: `OpenJDK 21.0.8 LTS` | **Git**: `2.45.1` | **`gh`**: autenticado (`matheusmmmp`) | **`databricks` CLI**: ausente
- **Instalados**: `numpy 2.2.2`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `PyYAML 6.0.2`, `pytest 9.2.0`
- **Pendentes (opcionais)**: `pyspark`, `delta-spark`, `pyarrow`, `lightgbm`, `xgboost`, `shap`, `mlflow`, `ruff`
