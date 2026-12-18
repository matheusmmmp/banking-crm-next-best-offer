# Pesquisa técnica e fontes primárias (17/12/2026)

| Fonte | Implicação para o projeto |
|---|---|
| [Santander Product Recommendation — dados](https://www.kaggle.com/competitions/santander-product-recommendation/data) e [avaliação](https://www.kaggle.com/c/santander-product-recommendation) | Snapshots mensais, 24 produtos, previsão de novas aquisições e MAP@7. Dataset não contém clientes reais do Santander Espanha, não representa sua base. Regras de competição devem ser aceitas antes de download. |
| [Databricks — Medallion](https://docs.databricks.com/aws/en/lakehouse/medallion) | Bronze/Silver/Gold; separação ingestão, qualidade e produtos analíticos. |
| [Point-in-time feature joins](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series) | Contrato temporal; usar máximo timestamp disponível na origem e testar que dados futuros não alteram passado. |
| [Databricks Free Edition](https://docs.databricks.com/aws/en/getting-started/free-edition-limitations) | Cotas, compute serverless, acesso externo restrito. Não prometer integrações sem teste. |
| [Databricks Declarative Automation Bundles](https://docs.databricks.com/aws/en/dev-tools/bundles) | Orquestração declarativa, versionamento, testes e CI/CD. |
| [MLflow 3 em Databricks](https://docs.databricks.com/aws/en/mlflow/mlflow-3-install) | Tracking + registro/model lifecycle em Unity Catalog quando disponível. |
| [Scikit-learn — leakage](https://scikit-learn.org/stable/common_pitfalls.html) | Fit de pipeline só no treino; transformar validação/teste sem fit. |
| [Scikit-learn — calibration](https://scikit-learn.org/stable/modules/calibration) | Separar calibração de modelagem; score de ranking não é probabilidade. |
| [XGBoost — learning to rank](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html) | Agrupar por query; ranker opcional, scores de relevância. |
| [SHAP TreeExplainer](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) | Explicabilidade de árvores; declarar espaço de saída e background. |
| [Power BI — star schema](https://learn.microsoft.com/en-us/power-bi/guidance/star-schema) | Modelo dimensional, grain explícito e medidas agregadas com denominadores. |
| [Microsoft — Databricks Power Query connector](https://learn.microsoft.com/en-us/power-query/connectors/databricks-azure) | Integração depende de workspace/credenciais; fallback por CSV. |
| [Gemini — prompt design](https://docs.cloud.google.com/gemini/platform/models/prompts/prompt-design-strategies) | Objetivo, contexto, instruções, restrições, critérios verificáveis. |
| [Gemini CLI — GEMINI.md](https://geminicli.com/docs/cli/gemini-md/) | Contexto permanente no repositório. |

As referências são técnicas, não garantias de versão instalada ou suporte no plano pessoal. O projeto não estima efetividade causal de ofertas nem reproduz metodologia interna de qualquer banco.
