# ADR-002: Perfis de Execução, Compatibilidade de Runtime e Fallback Local Explícito

- **Status**: Aprovado (E0)
- **Data**: 2026-12-18
- **Responsável**: Matheus Pereira

## Contexto
A máquina local de desenvolvimento executa Windows com **Python 3.13.0** e **OpenJDK 21.0.8**, sem `pyspark`, `delta-spark`, `lightgbm`, `xgboost`, `shap`, `mlflow` nem `databricks` CLI instalados até o momento. Além disso, o Databricks Free Edition possui cotas, compute serverless e restrições de rede/bibliotecas que precisam ser verificadas no runtime real antes de travar um lockfile definitivo para produção/dev em nuvem.

## Decisão
1. **Três perfis declarativos de configuração**:
   - `local-smoke` (`configs/smoke.yml`): usa exclusivamente dados sintéticos determinísticos (`data_kind: SYNTHETIC_SMOKE_ONLY`), execução local em CPU (`execution_engine: local_pandas_fallback`), sem Spark/Delta, voltado para CI rápido e testes de contrato/anti-leakage.
   - `databricks-dev` (`configs/dev.yml`): usa dados reais da competição em amostra determinística por hash de `customer_id` (antes de pivot/long), com PySpark + Delta Lake no Databricks (ou Spark local compatível) e orçamento explícito de linhas/memória para treino em CPU.
   - `full` (`configs/full.yml`): usa população completa da competição na engenharia Spark/Delta, com política explícita de amostragem documentada apenas no treino local/CPU caso necessário (nunca `collect()`/`toPandas()` do dataset integral).
2. **Transparência de fallback local**: toda execução que não rode sobre Spark + Delta real deve registrar explicitamente `execution_engine: local_pandas_fallback` nos metadados de run e em `docs/STATUS.md`. Nenhum teste local será reportado como evidência de execução Delta Lake ou Databricks.
3. **Compatibilidade Python / Java / Spark**:
   - No ambiente atual (**Python 3.13.0** + **OpenJDK 21.0.8**), o PySpark 3.5.x possui restrições conhecidas com Python 3.13 e Java 21. Para execução local Spark+Delta na E2, será necessário escolher uma das duas rotas (e travar `requirements.lock` após validação):
     - **Rota A (recomendada para paridade com Databricks Runtime 15/16)**: criar `.venv` com Python 3.11 ou 3.12 + Java 17 para Spark 3.5 / Delta 3.x, ou rodar diretamente no Databricks Runtime serverless.
     - **Rota B**: validar PySpark 4.0+ / Delta 4.x (compatível com Python 3.13 e Java 21) antes de gerar o lockfile local.
4. **Custo zero por padrão**: nenhuma infraestrutura paga, streaming, API online ou Kubernetes será provisionada.

## Consequências
- Mantém E1 100% reproduzível offline em qualquer máquina com `numpy`, `pandas`, `scikit-learn` e `PyYAML`.
- Impede falsas garantias de compatibilidade antes da verificação real do Databricks Runtime / venv dedicado na E2.
