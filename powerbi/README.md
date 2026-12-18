# Power BI — especificação de implementação
Grão agregado: evaluation_by_month (target_month, model, cohort, k, metric) e product_performance (target_month, product_id, model; eligible_count, selected_count, hit_count, total_positive_count). Acrescentar sum_AP e query_count para MAP ponderado. DimDate, DimProduct, DimModel, DimCohort. Sem IDs de cliente.
Páginas: (1) Resumo executivo (MAP, lift, volume, data); (2) comparação temporal e por produto; (3) seleção por orçamento e curva de ganhos; (4) SHAP agregado; (5) drift, qualidade, recertificação. Exemplo de cliente somente sintético.
Importe CSVs Gold agregados; alternativa SQL warehouse com conector autorizado. O relatório .pbix deve ser criado/validado no Power BI Desktop. Nenhum .pbix versionado neste repositório. Ver [model.md](model.md) e [measures.dax](measures.dax).
Exemplos DAX após materializar o esquema:
```dax
MAP at K = DIVIDE(SUM(FactRanking[sum_ap]), SUM(FactRanking[query_count]))
Selected precision = DIVIDE(SUM(FactProduct[hit_count]), SUM(FactProduct[selected_count]))
Population rate = DIVIDE(SUM(FactProduct[total_positive_count]), SUM(FactProduct[eligible_count]))
Lift = DIVIDE([Selected precision], [Population rate])
```
Filtre k, coorte e modelo único para não duplicar denominadores. Reconciliar medidas com métricas Python/SQL.
