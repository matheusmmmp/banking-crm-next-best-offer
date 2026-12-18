# Projeto de engenharia — Banking CRM Next Best Offer

## Objetivo e escopo
Dado histórico até o fechamento t, recomendar até 7 produtos ainda não possuídos, em ordem de probabilidade/score de nova aquisição em t+1. Validação offline de ranking (não campanha real). Portfolio independente para entrevista de Data Scientist II em CRM. Não usa dados do Bradesco. Base principal: Santander Product Recommendation (dados de competição, não representativos de clientes reais).

## Arquitetura
```mermaid
flowchart TB
  A[CSV autorizado / manifesto] --> B[Bronze Delta: ingestão]
  B --> C[Silver Delta: snapshots, qualidade]
  C --> D[Gold: features até t e candidatos]
  C --> E[Gold: labels em t+1 observados]
  D --> F[Treino/validação temporal]
  E --> F
  F --> G[MLflow: experimentos e registro]
  D --> H[Batch scoring, ranking Top K]
  G --> H
  H --> I[Gold: scores e monitoramento]
  E --> J[Avaliação offline]
  I --> J
  J --> K[Marts agregados / Power BI]
  I --> K
```

### Decisões (ADR inicial)
1. Batch mensal. Evita custo de servir API e complexidade online.
2. Separar tabela de candidatos da de labels. Follow-up futuro não define elegibilidade de scoring.
3. MAP@7 é métrica primária; ranking por cliente/mês. Reportar também clientes sem compra.
4. Baselines antes de árvore/ranker; não prometer ganho. Avaliação temporal auditável.
5. Treino de aprendizado de máquina CPU com amostra por hash de cliente se necessário; não coletar base completa em pandas.
6. Delta+Spark para engenharia de dados; MLflow para experimentos. Power BI somente marts agregados.
7. Repositório Git versiona exclusivamente código, testes, configurações e documentação; arquivos de dados e credenciais ficam bloqueados no `.gitignore`.
8. Sem informações de margem, exposição, consentimento ou controle: simulação de negócio e desenho A/B separados do que foi medido.

## Plano estimado
- Dia 1: download autorizado, ambiente, ingestão e qualidade, testes de labels.
- Dia 2: engenharia temporal, baseline, regressão logística, benchmark.
- Dia 3: LightGBM/XGBoost, tuning temporal, calibração, MLflow.
- Dia 4: avaliação final, SHAP, monitoramento, exports BI.
- Dia 5: Power BI Desktop, revisão reprodutível e entrevista.
Prazo condicional à disponibilidade de dados, acesso e cotas.

## Critérios mínimos de apresentação
Um slide/diagrama da arquitetura, tabela real de comparação, curva de ganhos do teste, exemplo sintético de ranking interpretável, limitações claras e um runbook. Se houver somente smoke sintético, dizer isso explicitamente.

Ver `docs/ADRs/`, `docs/DATA_CARD.md`, `docs/MODEL_CARD.md` e `docs/runbook.md` para decisões arquiteturais, schema, protocolo temporal e operação.
