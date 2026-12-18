# Modelo Estrela Power BI — Banking CRM Next Best Offer (NBO)

> **Transparência**: Power BI Desktop (Windows) é uma ferramenta externa; este repositório entrega os CSVs agregados reconciliados, o modelo dimensional, as medidas DAX ([measures.dax](measures.dax)) e o checklist de montagem até que o usuário abra e salve o arquivo `.pbix` real. Nenhum `.pbix` foi forjado nem publicado.

## 1. Modelo Dimensional (Star Schema)

```mermaid
erDiagram
  DimDate ||--o{ FactRankingMetrics : "target_month = month_key"
  DimDate ||--o{ FactProductPerformance : "target_month = month_key"
  DimDate ||--o{ FactMonitoringMonthly : "target_month = month_key"
  DimModel ||--o{ FactRankingMetrics : "model_id"
  DimModel ||--o{ FactProductPerformance : "model_id"
  DimModel ||--o{ FactMonitoringMonthly : "model_id"
  DimCohort ||--o{ FactRankingMetrics : "cohort"
  DimProduct ||--o{ FactProductPerformance : "product_id"
```

## 2. Dicionário de Tabelas e Grãos

| Tabela | Papel | Grão / Chave Primária | Privacidade |
|---|---|---|---|
| `DimDate` | Dimensão calendário mensal | `month_key` (`YYYY-MM`) | Agregado |
| `DimProduct` | Catálogo de produtos elegíveis | `product_id` | Agregado |
| `DimModel` | Metadados dos modelos comparados | `model_id` | Agregado |
| `DimCohort` | Coortes de avaliação | `cohort` | Agregado |
| `FactRankingMetrics` | Métricas de ranking por mês/modelo/coorte/K | `(run_id, target_month, model_id, cohort, k)` | Sem IDs |
| `FactProductPerformance` | Contagens agregadas de elegíveis, selecionados e acertos | `(run_id, target_month, model_id, product_id, k)` | Sem IDs |
| `FactMonitoringMonthly` | PSI de score, quantis, cobertura e drift de missingness | `(run_id, target_month, model_id, metric_name)` | Sem IDs |
| `SyntheticCustomerDemo` | Exemplo de ranking para página de demo | `(customer_id, cutoff_month, product_id)` | **Apenas `SYN-*`** (bloqueado para IDs reais) |

## 3. Páginas Recomendadas no Power BI Desktop
1. **Resumo Executivo**: cartão de `data_kind` (aviso explícito se sintético), `MAP at K` (`k=7`), `Weighted Lift vs Population`, `Total Queries`, `Zero Positive Share` e evolução mensal.
2. **Performance de Modelos**: comparação justa lado a lado (`B0`, `B1`, `B2`, `C1`, `C2`), filtro de `k` (`1/3/7`) e coorte, gráfico de `MAP at K`, `Weighted Recall at K` e `Weighted NDCG at K`.
3. **Cobertura e Produtos**: matriz por `DimProduct` com `Eligible Pairs`, `Selected Pairs`, `Captured Hits`, `Observed Population Rate`, `Selected Precision Rate` e `Weighted Lift vs Population`.
4. **Explicabilidade (SHAP)**: disponível após E5 (importância global e por produto agregada; sem identificadores reais).
5. **Monitoramento e Governança**: `Score PSI vs Train`, `Active Monitoring Alerts`, flag `label_matured` (atraso de 1 mês de maturação do rótulo) e cobertura do catálogo.
6. **Demo Cliente Sintético**: tabela filtrável por `SyntheticCustomerDemo[customer_id]` (`SYN-*`) exibindo produtos elegíveis, `rank`, `model_score` e `calibrated_probability`.

## 4. Instruções de Importação (CSV local / Fallback sem SQL Warehouse)
1. Gere os CSVs executando `python -m nbo.smoke --out outputs/smoke` (sintético) ou o pipeline de avaliação real após E5.
2. No Power BI Desktop: **Obter Dados -> Texto/CSV** e importe todos os arquivos de `outputs/<perfil>/powerbi/*.csv`.
3. Crie os relacionamentos `1:*` (direção única) conforme o diagrama acima.
4. Cole as medidas de [measures.dax](measures.dax) em uma tabela `_Medidas`.
5. **Checklist de reconciliação (A9)**:
   - Selecione um único `model_id`, `k=7`, `cohort=all_observable` e verifique se `MAP at K` no cartão bate exatamente com `metrics.json` (validado automaticamente por `tests/unit/test_powerbi_reconciliation.py`).
   - Se o Databricks SQL Warehouse estiver disponível e autorizado na E6, substitua a fonte CSV pelo conector Databricks mantendo exatamente o mesmo schema.
