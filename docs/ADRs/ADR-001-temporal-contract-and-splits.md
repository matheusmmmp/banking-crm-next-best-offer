# ADR-001: Contrato Temporal, Elegibilidade de Benchmark e Splits Selados

- **Status**: Aprovado (E0)
- **Data**: 2026-12-18
- **Responsável**: Matheus Pereira

## Contexto
O problema de Next Best Offer (NBO) no benchmark Santander Product Recommendation exige ordenar até $K=7$ produtos adicionais que um cliente pode adquirir no mês seguinte ($t+1$), usando apenas informações disponíveis até o fechamento mensal ($t$). Erros comuns em projetos de CRM offline incluem vazamento temporal (usar dados de $t+1$ para construir features ou selecionar candidatos), confundir ausência de snapshot com posse zero, descartar clientes sem novas compras do denominador de MAP@7 e fazer tuning usando o mês de teste.

## Decisão
1. **Chave de snapshot**: `(customer_id, as_of_month)` única após normalização de `as_of_month` para o primeiro dia do mês (`YYYY-MM-01`) no Silver ou período mensal `YYYY-MM` no contrato de referência.
2. **Candidatos (serving e offline)**: produto $p$ é elegível no benchmark em $t$ se e somente se o estado de posse em $t$ for **conhecido e igual a 0**. Ausência de linha, lacuna mensal ou `NULL` nunca são convertidos em 0. Esta regra define elegibilidade de benchmark, não elegibilidade legal, creditícia ou comercial.
3. **Labels (offline apenas)**: $y(c, p, t+1) = 1$ quando `state(c, p, t) == 0` e `state(c, p, t+1) == 1`; $y(c, p, t+1) = 0$ quando `state(c, p, t) == 0` e `state(c, p, t+1) == 0`. Somente meses **estritamente consecutivos** ($t \to t+1$) produzem `observed = True`. Se $t+1$ estiver ausente ou o estado em $t+1$ for `NULL`, `observed = False` e `y = NULL` (nunca criar negativos artificiais).
4. **Separação candidatos vs labels**: `product_candidates` depende apenas de dados $\le t$; `product_targets` é materializado separadamente. O pipeline de scoring nunca lê `product_targets`.
5. **Denominador e atrito**: clientes com zero novas contratações permanecem no denominador de MAP@7 (`AP@7 = 0`). Clientes com zero candidatos em $t$ (já possuem todos os 24 produtos) são válidos com lista vazia. Em avaliação offline, documenta-se explicitamente a diferença entre clientes ativos em $t$ e clientes com follow-up observável em $t+1$ (viés de atrito). Clientes novos sem observação anterior entram em coorte separada (`new_customer`).
6. **Protocolo pré-registrado por `target_month`** (congelado em `configs/protocol.yml`):
   - **Treino**: `target_month` de `2015-02` a `2016-01` (features até `2016-01 - 1m = 2015-12` para o último target de treino; lags usam histórico disponível $\le t$).
   - **Validação temporal**: `target_month` `2016-02` e `2016-03` (expanding window / rolling-origin registrando a origem de cada fold).
   - **Calibração**: `target_month` `2016-04` (isolado do treino e do tuning; população natural sem subamostragem de negativos).
   - **Teste final rotulado (selado)**: `target_month` `2016-05` (features até `2016-04`), aberto **uma única vez** após congelar modelo, calibrador e critérios.
   - **Scoring sem rótulo**: `target_month` `2016-06` usando snapshot/features até `2016-05` (sem usar `test_ver2` como teste rotulado e sem usar features de junho).
7. **Sem features demográficas no baseline**: `customer_id` é chave de join/grupo, nunca feature. O baseline usa apenas comportamento e posse; atributos demográficos não entram sem revisão explícita e ficam restritos a diagnósticos de auditoria com cautela.

## Consequências
- Garante comparabilidade justa entre B0, B1, B2, C1, C2 (e C3 se viável) sobre a mesma população e os mesmos candidatos.
- Qualquer divergência nos meses efetivamente presentes nos CSVs do Kaggle obriga interrupção antes do treino e abertura de novo ADR documentando a adaptação.
