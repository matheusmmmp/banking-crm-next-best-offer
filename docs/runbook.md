# Runbook Operacional — Banking CRM: Next Best Offer (NBO)

Procedimento operacional padrão para execução mensal batch, rollback, reprocessamento idempotente, travas de qualidade e recertificação humana.

---

## 1. Fluxo Mensal Padrão (Batch)
1. **Verificação de entrada**: gerar/validar manifesto SHA-256 dos arquivos brutos (`python scripts/generate_manifest.py`) e conferir schema e meses presentes.
2. **Ingestão Bronze -> Silver + Quarantine**: validar unicidade de `(customer_id, as_of_month)`, domínio `{0, 1, NULL}` dos 24 produtos e taxa de quarentena `<= max_quarantine_rate`.
3. **Feature Engineering & Candidatos**: gerar `customer_features` ($\le t$) e `product_candidates` (`state == 0` em $t$) com `feature_version` e `max_source_month <= cutoff_month`.
4. **Scoring & Ranking**: executar `score_cutoff_batch` usando o modelo marcado com alias `champion` (promoção manual aprovada), aplicar calibrador congelado, gerar `recommendation_scores` validado por A2 e gravar de forma idempotente por `(run_id, cutoff_month)`.
5. **Monitoramento & Export BI**: calcular PSI de scores (bins do treino), drift de missingness, cobertura do catálogo e exportar CSVs agregados estrela sem IDs reais.

---

## 2. Travas de Qualidade e Quebra de Schema (Fail-Fast)
O pipeline **interrompe imediatamente** (`DataQualityError` / falha de contrato) quando ocorrer qualquer uma das condições abaixo:
- Coluna obrigatória ausente ou renomeada no CSV bruto (`Schema mismatch`).
- Chave `(customer_id, as_of_month)` duplicada na carga (`fail_on_duplicate_keys=true`).
- Taxa de registros enviados para `silver_quarantine` acima do limite do perfil (`max_quarantine_rate`).
- Produto já possuído, desconhecido, duplicado ou score não-finito tentando entrar em `recommendation_scores` (`validate_recommendations`).
- Tentativa de exportar coluna `customer_id`/`ncodpers` em tabelas agregadas de BI ou ID fora do prefixo `SYN-*` na tabela de demo sintética.

**Ação**: inspecionar a tabela/arquivo de quarantine e o log JSON estruturado, corrigir a origem ou abrir ADR se houver mudança legítima de schema, e reprocessar o mês afetado.

---

## 3. Reprocessamento Idempotente
- Toda gravação Gold (`recommendation_scores`, `evaluation_by_month`, `monitoring_monthly`) é particionada/chaveada por `(run_id, cutoff_month)` ou `(run_id, target_month)`.
- **Em Spark/Delta (E2/E6)**: usar `replaceWhere` na partição do mês/run ou `MERGE` com chave única verificada.
- **No fallback local**: `write_idempotent_slice` grava em arquivo temporário e faz substituição atômica validando unicidade de chave — reexecutar o mesmo mês nunca duplica linhas.

---

## 4. Rollback para Última Versão Aprovada
Quando monitoramento apontar degradação crítica (ex.: `score_psi_vs_train >= 0.25`, queda abrupta de cobertura do catálogo, aumento de missingness > 10 p.p. ou regressão confirmada após maturação do rótulo em $t+1$):
1. **Conter**: pausar o job mensal de scoring antes da entrega ao CRM.
2. **Reverter alias**: no MLflow / Unity Catalog Registry, mover o alias `champion` de volta para a versão anterior aprovada (`previous_champion_version`) e registrar motivo no changelog de governança.
3. **Reprocessar**: executar `score_cutoff_batch` para o `cutoff_month` afetado com novo `run_id` vinculado ao `model_version` restaurado.
4. **Auditar**: confirmar via `validate_recommendations` e reconciliação de contagens que o output substituiu a partição sem duplicidades.

---

## 5. Recertificação Humana e Governança (LGPD)
- **Promoção nunca automática**: nenhum modelo vira `champion` apenas porque um job terminou. Exige revisão humana de MAP@7, IC bootstrap, calibração (Brier/ECE), cobertura, estabilidade por produto e auditoria de grupos.
- **Atraso de maturação do rótulo**: métricas de negócio e MAP@7 só maturam após o fechamento do mês seguinte ($t+1$). Antes da maturação (`label_matured = false`), monitorar apenas PSI, distribuição de scores, missingness e cobertura.
- **LGPD**: minimização de dados (baseline estritamente comportamental/posse, sem variáveis demográficas), acesso restrito ao workspace, nenhum dado bruto/token em Git e zero identificadores individuais no Power BI. Este runbook é um desenho de boas práticas de portfólio e **não** constitui certificação legal.
