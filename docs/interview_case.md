# Guia de Entrevista e Defesa de Portfólio — Banking CRM: Next Best Offer (NBO)

Material de apoio de **Matheus Pereira** para entrevistas de **Data Scientist II em Modelagem de CRM** (projeto independente de portfólio; não utiliza dados do Bradesco nem reproduz sistemas bancários de produção).

---

## 1. Roteiro de Apresentação em 3 Minutos (Pitch)

1. **Problema de negócio e recorte honesto (30s)**
   > "Construí um pipeline batch mensal de *Next Best Offer* bancário usando o benchmark público Santander Product Recommendation (24 produtos, snapshots mensais). A cada fechamento mensal $t$, o sistema ordena até 7 produtos ainda não possuídos que o cliente tem maior propensão a adquirir em $t+1$. Desde o início, separei **ranking de propensão** de **causalidade/ROI comercial**, porque o dataset não tem grupo de controle, exposição de campanha, margem ou custo de contato."

2. **Arquitetura e contratos anti-vazamento (60s)**
   > "Em vez de entregar um notebook solto, estruturei o projeto em camadas Medallion (Bronze, Silver com Quarantine, Gold) e separei fisicamente `product_candidates` (serving-safe, só usa dados $\le t$ onde `state == 0`) de `product_targets` (offline, join estritamente consecutivo $t \to t+1$). Nunca converti `NULL` ou ausência de mês em 0, mantive clientes sem novas compras no denominador de MAP@7 e criei testes automatizados provando que adicionar meses futuros não altera em nada features, candidatos ou scores do passado."

3. **Protocolo temporal selado e evolução de modelos (50s)**
   > "Fixei um protocolo temporal pré-registrado por `target_month`: treino até `2016-01`, validação em janela expansiva (`2016-02` e `2016-03`), calibração isolada em `2016-04` (Platt/Isotonic medida por Brier e ECE), teste final **selado** em `2016-05` aberto uma única vez e scoring sem rótulo em `2016-06`. A comparação começa justa com baselines (`B0` popularidade condicional, `B1` popularidade segmentada, `B2` Regressão Logística One-vs-Rest com afinidade de coocorrência fitada só no treino) antes de LightGBM/XGBoost."

4. **Governança, Monitoramento e BI (40s)**
   > "Pensando em operação de CRM bancário, incluí verificação SHA-256 dos arquivos brutos, escrita idempotente, monitoramento mensal com PSI (bins fixados no treino), atraso de maturação do rótulo, e exportação em modelo estrela para Power BI sem nenhum identificador individual de cliente — reconciliando `MAP@K` por `SUM(sum_ap) / SUM(query_count)` em DAX para nunca cair na armadilha de média de médias."

---

## 2. Decisões Técnicas Que Diferenciam um DS II Sênior

| Decisão | Por que importa em CRM Bancário | Como defender na entrevista |
|---|---|---|
| **Separar `product_candidates` de `product_targets`** | Em produção no dia $t$, você não sabe se o cliente vai existir no mês $t+1$. | "Se eu escolhesse candidatos só para quem apareceu em $t+1$, eu criaria viés de seleção/sobrevivência no serving. Por isso reporto explicitamente o `attrition_report` no offline." |
| **Nunca tratar `NULL` ou lacuna mensal como `0`** | Uma falha de carga ou cliente ausente em fevereiro não significa que ele não tinha o produto ou recusou oferta. | "Só meses estritamente consecutivos geram rótulo observado (`observed=True`). Lacunas ficam fora do rótulo para não fabricar falsos negativos." |
| **Por que `B2` One-vs-Rest em vez de logística global aditiva sem interações** | Em um modelo linear global $\text{logit}(p) = \beta_{\text{produto}} + \beta_{\text{cliente}} x_c$, o termo do cliente é constante entre os produtos do mesmo cliente — logo o ranking *dentro* do cliente fica quase igual à popularidade! | "Observei isso na prática no smoke: a logística aditiva melhorava PR-AUC global (entre clientes), mas empatava com B0 no MAP@7. Ao passar para One-vs-Rest (ou interações/árvores), cada produto aprende pesos próprios e personaliza o ranking intra-cliente." |
| **Calibração em mês isolado (`2016-04`)** | Em CRM, scores brutos não são probabilidades comparáveis entre produtos de raridades diferentes, e ajustar calibração no treino causa overfitting. | "Separei abril/2016 exclusivamente para calibrar na população natural, medindo Brier e ECE. E nunca chamo score de Ranker de probabilidade." |
| **Ranking vs Causalidade (e desenho de A/B)** | Alta propensão orgânica não significa alto *uplift* incremental (muitos comprariam sem oferta — *sure things*). | "Offline eu meço capacidade de ordenar propensão e simulo captura sob orçamento de contatos (1/5/10/20%). Para medir ROI real, proponho teste A/B randomizado por cliente, com grupo controle holdout, guardrails de cancelamento/fadiga de contato, respeito a opt-out/LGPD e análise ITT." |
| **Power BI com `sum_ap` e `query_count`** | Tirar média mensal de `MAP@7` no BI distorce o indicador quando o volume de clientes muda mês a mês. | "Exportei os numeradores e denominadores no grão exato e escrevi teste automatizado que reconcilia as fórmulas DAX com o Python até a 12ª casa decimal." |

---

## 3. Perguntas Difíceis de Entrevista (e Respostas Curtas)

1. **"Como você garante que não houve *data leakage*?"**
   - Quatro camadas: (i) barreira física `month <= cutoff_month` no feature builder; (ii) janelas 1/3/6m por calendário, não por contagem de linhas; (iii) imputação, escala, segmentos e matriz de coocorrência fitados estritamente no treino de cada fold; (iv) teste automatizado `test_adding_future_data_never_changes_past_candidates_features_or_cohorts`.
2. **"E se um produto tiver raríssimas aquisições (ex.: 2 casos no treino)?"**
   - "Eu não descarto silenciosamente o produto do catálogo. O `B2` verifica suporte mínimo (`min_positives`) e faz fallback transparente para a taxa condicional `B0`, registrando `status=fallback_b0` e o suporte nas métricas binárias (`PR-AUC=None` quando há classe única)."
3. **"Por que não usou variáveis demográficas (idade, sexo, renda, região) no baseline?"**
   - "Por minimização de risco regulatório/LGPD e rigor metodológico: primeiro estabeleço o ganho puramente comportamental e de posse. Atributos demográficos só entrariam após revisão explícita de governança e auditoria de fairness como diagnóstico."
4. **"Como você lidaria com o volume de dados real do Santander (~13,6 milhões de linhas) sem estourar memória?"**
   - "Nunca faço `.collect()` ou `.toPandas()` na base inteira. Faço engenharia de dados em PySpark/Delta no Databricks e, para treino CPU em dev/local, aplico amostragem determinística por hash de `customer_id` **antes** do unpivot/long, mantendo o histórico completo de cada cliente amostrado."
5. **"O que falta para isso ir para produção em um banco de verdade?"**
   - "Elegibilidade legal/creditícia e suitability, regras de opt-in/opt-out e LGPD, limite de frequência de contatos (anti-fadiga), integração com canais (app/gerente/push), custo/margem por produto, e um experimento A/B controlado antes de escalar."

---

## 4. Regra de Ouro de Honestidade na Entrevista
- **Nunca apresente resultados do `local-smoke` como resultados do dataset Santander.** Diga claramente o que já rodou em dados reais vs o que está validado em fixture sintética (`docs/STATUS.md`).
- **Nunca chame Lift histórico offline de conversão incremental ou ROI.**
- **Nunca afirme que um `.pbix` ou job Databricks foi publicado se ainda estiver marcado `NOT RUN` em `docs/STATUS.md`.**
