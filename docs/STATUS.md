# Status inicial — 17/12/2026

| Etapa | Status | Evidência |
|---|---|---|
| E0 desenho e pesquisa | PASS | docs/PROJETO.md, docs/REFERENCIAS.md, PROMPT_GEMINI_NBO.md |
| E1 contratos e métricas locais | PASS | PYTHONPATH=src python -m unittest discover -s tests -v — 8 testes, OK |
| E1 smoke sintético | PASS | PYTHONPATH=src python -m nbo.smoke — 300 consultas, pipeline popularidade/logística executado |
| E2 aquisição dataset / Spark / Delta | BLOCKED | dataset Kaggle não baixado; runtime Spark/Delta ausente |
| E3 engenharia temporal completa | NOT RUN | somente contrato local de snapshots, elegibilidade e labels testado |
| E4 LightGBM, XGBoost, calibração, MLflow | NOT RUN | especificados, dependências opcionais ainda não instaladas |
| E5 teste final Santander / SHAP | NOT RUN | sem dataset e execução autorizada |
| E6 Databricks job / Power BI | NOT RUN | documentação e DAX de referência, não executados; sem .pbix |
| E7 GitHub Actions | NOT RUN | workflow configurado, remoto GitHub requer autenticação |
| E7 Git local | PASS | commit inicial e bundle Git criado para clonagem |

O smoke local não representa o desempenho em dados bancários. A regressão logística e a popularidade foram executadas com dados sintéticos; nenhuma conclusão substantiva foi tirada. A simulação tem 8 produtos inventados, não os 24 da competição. A avaliação real seguirá o protocolo temporal pré-definido apenas após obter o dataset.

Ambiente local verificado: Python 3.12.16 | numpy 2.3.5 | pandas 2.2.3 | scikit-learn 1.8.0
