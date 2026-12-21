# Banking CRM — Next Best Offer (NBO)

Pipeline mensal de **Next Best Offer** bancário: a cada fechamento de mês $t$, ordena para cada cliente até 7 produtos que ele ainda não tem, pela propensão de contratá-los em $t+1$. Projeto independente de portfólio sobre o benchmark público [Santander Product Recommendation](https://www.kaggle.com/competitions/santander-product-recommendation/data) (24 produtos, snapshots mensais de 2015-01 a 2016-05). Não usa dados nem sistemas de nenhum banco real.

## Em resumo

| Pergunta | Resposta |
|---|---|
| **Problema** | Quais produtos oferecer a cada cliente no próximo ciclo de campanha, com orçamento de contato limitado. |
| **Saída** | Top-7 por cliente e mês, com score calibrado e desempate determinístico. |
| **Métrica principal** | MAP@7 (clientes sem nova compra ficam no denominador). Também Recall/NDCG@K, PR-AUC, Brier, ECE e captura por orçamento de contato (1/5/10/20 % da base). |
| **Modelos** | Popularidade (`B0`), popularidade por segmento (`B1`), regressão logística por produto (`B2`) e ablação só com posse (`B2_possession`). LightGBM (`C1`) e XGBoost (`C2`) estão implementados. |
| **Validação** | Temporal: treino até 2016-01, validação expansiva em 2016-02/03, calibração em 2016-04, teste final em 2016-05 aberto uma vez só. |
| **O que não mede** | Efeito causal da oferta nem ROI. Isso exige experimento com grupo controle (ver *Limitações*). |

## Estado atual

> **Os resultados abaixo são de dados sintéticos de teste, não do Santander.** O pipeline completo roda ponta a ponta em dados sintéticos e no CI; a execução no dataset real é a próxima etapa ([docs/STATUS.md](docs/STATUS.md)).

| Modelo (dados sintéticos, 270 clientes-mês) | MAP@7 | PR-AUC | Brier (calibrado) |
|---|---:|---:|---:|
| `B0` popularidade | 0,191 | 0,118 | 0,074 |
| `B1` popularidade por segmento | 0,189 | 0,123 | 0,074 |
| `B2` logística por produto | 0,174 | 0,107 | 0,075 |

`B0` vencer aqui é o esperado: no gerador sintético ([src/nbo/synthetic.py](src/nbo/synthetic.py)) a chance de compra é a taxa base do produto multiplicada por um fator do cliente, então a melhor ordem dentro de cada cliente é exatamente a popularidade. Esses dados testam contratos e infraestrutura, não comparam modelos.

## Decisões que importam em CRM

- **Candidato ≠ alvo.** Quem é elegível no mês $t$ (produto ainda não possuído, só dados até $t$) é definido sem olhar $t+1$. Assim o scoring em produção usa a mesma regra da avaliação, e a perda de clientes entre $t$ e $t+1$ é reportada à parte em vez de enviesar a amostra.
- **Lacuna não é zero.** Mês faltante ou produto nulo nunca vira "não possui": só meses consecutivos geram rótulo.
- **Sem vazamento.** Janelas de 1/3/6 meses são de calendário; imputação, segmentos e coocorrência são ajustados só no treino de cada fold; um teste automatizado prova que acrescentar meses futuros não altera nenhuma feature ou score do passado.
- **Baselines primeiro.** Todo modelo é comparado com popularidade na mesma população e com IC bootstrap pareado por cliente.
- **Probabilidade calibrada.** Calibração (Platt ou isotônica) ajustada num mês separado, para que scores de produtos raros e comuns sejam comparáveis.
- **Operação.** Monitoramento mensal com PSI e drift de nulos, export em modelo estrela para Power BI (MAP@K agregado como soma/contagem, nunca média de médias) e job Databricks em YAML.

## Limitações

- Propensão alta não é efeito da oferta: muitos clientes comprariam sem contato. Para medir ganho real seria preciso um teste A/B randomizado por cliente, com grupo de controle, limite de contatos e análise por intenção de tratar.
- O benchmark não tem margem, custo de canal, elegibilidade de crédito, suitability nem consentimento — itens obrigatórios antes de qualquer uso real.
- Databricks e Power BI estão especificados (YAML, DAX, modelo estrela), mas não foram executados em workspace nem em `.pbix`.

## Como rodar

Requisitos: Python ≥ 3.10.

```bash
git clone https://github.com/matheusmmmp/banking-crm-next-best-offer.git
cd banking-crm-next-best-offer
python -m pip install -e .
python scripts/run_pipeline.py              # ponta a ponta em dados sintéticos
python -m unittest discover -s tests -v     # 38 testes (2 de Spark são opcionais)
```

Modelos de árvore, SHAP e MLflow: `python -m pip install -e ".[models]"` e
`nbo synthetic-all --out outputs/demo-trees --models B0,B1,B2,B2_possession,C1,C2 --tracking`.

**Dados reais.** Os CSVs da competição não são versionados (licença do Kaggle). Aceite as regras da competição, salve `train_ver2.csv` e `test_ver2.csv` em `data/raw/` e gere o manifesto:

```bash
python scripts/generate_manifest.py --raw-dir data/raw --out data/raw/manifest.json
```

Para Spark/Delta ou Databricks: `python -m pip install -e ".[spark]"`, perfis em [configs/](configs/) e bundle em [databricks.yml](databricks.yml) (compatibilidade em [ADR-002](docs/ADRs/ADR-002-runtime-and-profiles.md)).

## Estrutura

```text
src/nbo/
├── contracts.py      # elegibilidade, rótulos t→t+1, atrito
├── ingest.py         # manifesto SHA-256, Bronze/Silver/Quarentena, escrita idempotente
├── spark_prepare.py  # mesmas transformações em PySpark
├── features.py       # features point-in-time (1/3/6m, transições, recência, coocorrência)
├── labels.py         # splits temporais e folds expansivos
├── baselines.py      # B0, B1, B2 e calibração
├── train.py          # treino, ablação, LightGBM/XGBoost, MLflow
├── score.py          # scoring mensal sem rótulos
├── ranking.py        # Top-K determinístico
├── metrics.py        # MAP@K, NDCG, PR/ROC-AUC, bootstrap, orçamento de contato
├── monitoring.py     # PSI, drift de nulos, cobertura
├── explain.py        # SHAP
├── export.py         # export Power BI em estrela
└── pipeline.py       # CLI `nbo`
configs/  sql/  powerbi/  scripts/  tests/  docs/
```

Documentação: [STATUS](docs/STATUS.md) · [Model Card](docs/MODEL_CARD.md) · [Data Card](docs/DATA_CARD.md) · [Runbook](docs/runbook.md) · ADRs [001](docs/ADRs/ADR-001-temporal-contract-and-splits.md), [002](docs/ADRs/ADR-002-runtime-and-profiles.md), [003](docs/ADRs/ADR-003-medallion-and-gold-schemas.md) · [Power BI](powerbi/model.md)
