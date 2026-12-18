# SQL e Delta Lake
Implementar no Databricks conforme especificação, usando catálogo/schema configuráveis e chaves únicas (customer_id, month). DDL e MERGE devem ser validados no runtime escolhido, não presumidos. 
Gold labels se obtêm com join do candidato em t ao snapshot t+1 exato, sem preencher estado nulo. O pipeline de scoring não consulta labels.
SQL de referência conceitual (após unpivot em silver_customer_product):
```sql
SELECT c.customer_id, c.month AS cutoff_month, add_months(c.month, 1) AS target_month,
       c.product_id, n.state IS NOT NULL AS observed,
       CASE WHEN n.state IS NOT NULL THEN n.state ELSE NULL END AS y
FROM silver_customer_product c
LEFT JOIN silver_customer_product n
  ON c.customer_id = n.customer_id AND c.product_id = n.product_id
  AND n.month = add_months(c.month, 1)
WHERE c.state = 0;
```
Normalizar month para primeiro dia do mês no Silver e validar unicidade. Query não executada aqui.
