# Status do Projeto — 24/12/2026

| Etapa | Critério | Status | Evidência / Motivo |
|---|---|---|---|
| **E0** Auditoria de repo, ambiente e Git local | A8 (parcial) | **PASS** | Histórico do starter (`4d44ac8`) restaurado em `main`; ADRs (`ADR-001` a `ADR-003`), `docs/BACKLOG.md` e `configs/{smoke,dev,full}.yml` carregados e validados pelo código. |
| **E1** Contratos, ranking determinístico, métricas e anti-leakage | A1, A2, A3, A4 | **PASS** | `python -m unittest discover -s tests -v` — em 24/12/2026 (branch `feat/databricks-port-e0-e4`): **50 testes, OK, 4 skipped** (Spark/Delta e MLflow opt-in; rodam nos jobs `spark-delta` e `models-and-tracking` do CI). Em 21/12/2026 eram 38. |
| **E2-prep** Manifesto SHA-256, quarantine, idempotência local e módulo PySpark | A6 (local) | **PASS** | `src/nbo/ingest.py`, `src/nbo/spark_prepare.py` (janelas `Window.rangeBetween`, `xxhash64`, `bounded_to_pandas`), `scripts/generate_manifest.py` e `sql/{bronze,silver}/ddl_*.sql`. **PySpark/Delta runtime: SKIPPED/BLOCKED** (não instalados localmente). |
| **E2** Download Kaggle + ingestão | A6 | **PASS local / Delta NOT RUN** | Dados baixados em 21/12/2026 para `data/raw/` (gitignored), manifesto SHA-256 gerado; ingestão local em pandas (`src/nbo/competition.py`) com amostra por hash. Spark/Delta: PASS no CI e no Free Edition em 24/12/2026 (ver P0–P4). |
| **E3 (local)** Features PIT (1/3/6m, transições, recência, coocorrência) + splits selados | A3, A5 (local) | **PASS** | `src/nbo/features.py` (`pit_windows_v2`) e `src/nbo/labels.py` (folds expansivos + guarda `SealedTestViolationError`) validados em fixture sintética. **Dados Santander: NOT RUN.** |
| **E4 (local)** CLI `nbo`, B0/B1/B2/B2_possession, freeze SHA-256 e calibração isolada | A5, A7 (local) | **PASS** | `nbo synthetic-all --out outputs/cli_smoke` OK: validação expansiva, seleção de candidato (`B0`, não promovido), `models.joblib` + `frozen.json` com verificação SHA-256, trava atômica `final_opened.json` (`open("x")`) e scoring sem rótulo (`labels_used=false`). **C1/C2/MLflow/SHAP: implementados em `train.py`/`explain.py`, BLOCKED para execução** (`lightgbm`, `xgboost`, `mlflow`, `shap` não instalados). |
| **E5 (local, amostra 2 %)** Teste final `2016-05`, SHAP e scoring `2016-06` | A5, A7 | **PASS (amostra)** | Run `real_20261221` (perfil `local-competition`, 19.371 clientes por hash, commit `27619c0`): duração do treino não registrada (o log só tem o horário de fim, `frozen.json` às 14:09:21 UTC), teste aberto uma vez (`final_opened.json`), SHAP para C1/C2, scoring de 18.877 clientes sem rótulo. Base completa via Spark/Delta: NOT RUN. |
| **E6 (local)** Monitoramento PSI, DAB YAML, Power BI estrela + DAX `HASONEVALUE` | A9 (local), A10 (YAML) | **PASS parcial** | `python scripts/verify_bi.py outputs/cli_smoke/bi` PASS (`12` linhas ranking, `32` linhas produto reconciliadas); `databricks.yml` e `resources/jobs.yml` validados por parser YAML. **Databricks runtime (`bundle validate`/deploy) e Power BI Desktop (`.pbix`): NOT RUN.** |
| **E7** Documentação (`DATA_CARD`, `MODEL_CARD`, `runbook`) e GitHub CI | A7, A8 | **PASS** | Repositório **público** `matheusmmmp/banking-crm-next-best-offer` publicado após auditoria de segurança, PR #1 aberto (`feat/e4-e6-unified-pipeline-spark-dab` -> `main`), **GitHub Actions `local-smoke` VERDE** (`push` run `50308762406`; `pull_request` run `50308835964`; zero CSVs/tokens no histórico). |
| **P0–P4** Porte Databricks/nuvem ([ADR-004](ADRs/ADR-004-portabilidade-databricks-cloud.md)) | — | **PASS local + CI / Databricks parcial** | Configs no wheel; `RunStore` local/`/Volumes`/fsspec; MLflow pyfunc + registro sem alias. CI run 51342069653 (commit `fd33178`): `smoke`, `models-and-tracking`, `spark-delta` (3 testes, nenhum pulado) e `wheel` PASS. Free Edition, 24/12/2026, target `dev`: `bundle validate`/`deploy` PASS; `ingest` (13.647.309 linhas, 0 em quarentena, SHA-256 `51f919f6…` = manifesto) e `prepare` (`data_version` e 276.102 linhas iguais às da run `real_20261221`) PASS; `train` **FAIL por falta de memória** (compute serverless do Free Edition não é redimensionável). Target `azure` (job cluster single-node): **NOT RUN**, sem workspace. |
| **Não regressão do treino (pós-teste, sem reabrir 2016-05)** | — | **PASS local** | Commit `a5ed72a` (memória: matriz float32 em C1/C2, sem cópias redundantes, `gc` entre folds e modelos). Retreino local na amostra de 2 % da run `real_20261221`, só treino e validação: os **12 MAP@7 de validação (6 modelos × 2016-02/03) são idênticos** a `outputs/real_20261221/validation.csv`, com os mesmos pares de treino (4.087.027 / 4.506.764), a mesma `data_version` e o mesmo candidato (`C2`). 885 s; pico de RSS entre 13,4 e 14,3 GiB em duas medições (o maior no fit GBDT). Free Edition, run `dbx_repro_002` (job run 287438596433028): ingest e prepare PASS, `train` **FAIL por falta de memória** de novo (2 tentativas). O treino no Databricks aguarda o target `azure`. |

## Métricas Sintéticas do CLI Unificado (`nbo synthetic-all --out outputs/cli_smoke`)
> **Aviso**: `data_kind = SYNTHETIC_SMOKE_ONLY`, `execution_engine = local_pandas_fallback`, target sintético `2015-07` (270 queries observáveis). **Não representam desempenho no Santander nem qualquer ganho causal/comercial.**

| Modelo | MAP@7 | PR-AUC (micro) | ROC-AUC (micro) | Brier (cal) | ECE (cal) |
|---|---:|---:|---:|---:|---:|
| `B0` (candidato selecionado na validação) | 0.1910 | 0.1181 | 0.6334 | 0.0737 | 0.0238 |
| `B1` | 0.1886 | 0.1233 | 0.6138 | 0.0737 | 0.0291 |
| `B2` (OvR + janelas 1/3/6m + coocorrência) | 0.1738 | 0.1071 | 0.5817 | 0.0747 | 0.0260 |
| `B2_possession` (ablação posse/recência) | 0.1738 | 0.1050 | 0.5810 | 0.0748 | 0.0267 |

## Ambiente Local Verificado (18/12/2026)
- **OS**: Windows | **Python**: `3.13.0` | **Java**: `OpenJDK 21.0.8 LTS` | **Git**: `2.45.1` | **`gh`**: autenticado (`matheusmmmp`) | **`databricks` CLI**: ausente
- **Instalados**: `numpy 2.2.2`, `pandas 2.2.3`, `scikit-learn 1.6.1`, `joblib 1.4.2`, `PyYAML 6.0.2`, `pytest 9.2.0`
- **Pendentes (opcionais)**: `pyspark`, `delta-spark`, `pyarrow`, `lightgbm`, `xgboost`, `shap`, `mlflow`, `ruff`

## Métricas Reais — Santander, amostra de 2 % (run `real_20261221`, teste `2016-05`)

| Modelo | MAP@7 validação (média) | MAP@7 teste | Δ vs B0 (IC 95 %) |
|---|---:|---:|---:|
| `B0` | 0.0235 | 0.0191 | — |
| `B1` | 0.0263 | 0.0215 | +0.0024 [0.0018; 0.0029] |
| `B2` | 0.0288 | 0.0248 | +0.0058 [0.0049; 0.0067] |
| `B2_possession` | 0.0285 | 0.0236 | +0.0046 [0.0038; 0.0055] |
| `C1` | 0.0240 | 0.0207 | +0.0016 [0.0006; 0.0024] |
| `C2` (candidato) | 0.0291 | 0.0242 | +0.0051 [0.0042; 0.0060] |

Fonte: `outputs/real_20261221/validation.csv`, `final_metrics.json`, `bi/paired_bootstrap_ci.csv` (não versionados).
