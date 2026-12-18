# ADR-003: Arquitetura Medallion, Contratos Gold e Isolamento de Dados no BI

- **Status**: Aprovado (E0)
- **Data**: 2026-12-18
- **Responsável**: Matheus Pereira

## Contexto
O pipeline mensal precisa ser auditável, idempotente, resistente a falhas de qualidade de dados e seguro em relação às restrições de privacidade/regras do Kaggle e princípios de minimização da LGPD.

## Decisão
1. **Camada Bronze**: ingestão imutável dos CSVs originais acrescida de metadados técnicos (`source_file`, `file_sha256`, `ingest_ts`, `data_version`, `run_id`) e manifesto SHA-256 validado antes de qualquer transformação.
2. **Camada Silver**: tipagem explícita, parsing de `fecha_dato` para `as_of_month` (`YYYY-MM-01`), normalização de campos e validação de unicidade de `(customer_id, as_of_month)` e domínio `{0, 1, NULL}` para os 24 produtos. Registros inválidos (chave nula, data inválida, estado de produto fora de `{0, 1, NULL}` ou duplicidade sem regra de desempate autorizada) são direcionados à tabela/fila de **quarantine**; violações acima dos limites configurados de data quality interrompem o pipeline (fail-fast).
3. **Camada Gold** (tabelas lógicas com schema explícito e escrita idempotente por `run_id` / `cutoff_month` / `target_month`):
   - `customer_features(customer_id, cutoff_month, features..., max_source_month, feature_version)`
   - `product_candidates(customer_id, cutoff_month, product_id, candidate_reason, state_at_cutoff)`
   - `product_targets(customer_id, cutoff_month, target_month, product_id, observed, y)`
   - `recommendation_scores(run_id, customer_id, cutoff_month, target_month, product_id, rank, model_score, calibrated_probability, eligible, model_version, data_version, reason_code)`
   - `evaluation_by_month(run_id, target_month, model, cohort, k, metric, value, sample_n, sum_ap, query_count)`
   - `product_performance` e `monitoring_monthly`
4. **Marts e Power BI**: Power BI consome exclusivamente tabelas agregadas em modelo estrela (`DimDate`, `DimProduct`, `DimModel`, `DimCohort`, fatos por grão explícito). IDs reais de clientes nunca são exportados para o BI; exemplos individuais de explicabilidade utilizam exclusivamente clientes sintéticos (`SYN-*`).
5. **Reprocessamento idempotente**: reexecutar ingestão ou scoring para o mesmo `(run_id, month)` substitui a partição/fatia de forma determinística sem duplicar chaves.

## Consequências
- Facilita auditoria de ponta a ponta entre `data_version`, `feature_version`, `model_version` e `run_id`.
- Garante que nenhuma tabela de BI ou repositório Git contenha dados brutos ou identificadores individuais da competição.
