# Banking CRM — Next Best Offer (NBO)

Pipeline batch mensal de **Next Best Offer (NBO)** bancário construído por **Matheus Pereira** como projeto independente de portfólio para modelagem de CRM. A cada fechamento mensal ($t$), o sistema ordena até $K=7$ produtos bancários ainda não possuídos que cada cliente tem maior propensão a adquirir em $t+1$, separando **ranking de propensão** de **causalidade/ROI comercial**.

> **Aviso de escopo**: projeto independente baseado no benchmark público [Santander Product Recommendation](https://www.kaggle.com/competitions/santander-product-recommendation/data). Não utiliza dados nem sistemas de produção de nenhum banco real.

---

## Execução Rápida (Instalar e Rodar)

Requisitos: Python `>= 3.10`.

```bash
git clone https://github.com/matheusmmmp/banking-crm-next-best-offer.git
cd banking-crm-next-best-offer
python -m pip install -e .
python scripts/run_pipeline.py
```

O comando `python scripts/run_pipeline.py` executa de ponta a ponta o perfil `local-smoke` (dados sintéticos determinísticos marcados como `SYNTHETIC_SMOKE_ONLY`):
1. Ingestão Bronze → Silver + Quarantine com travas de qualidade e escrita idempotente.
2. Engenharia de features *point-in-time* ($\le t$: janelas de calendário 1/3/6m, transições, recência e afinidade de coocorrência fitada só no treino).
3. Validação temporal expansiva (`B0`, `B1`, `B2` One-vs-Rest e ablação `B2_possession`), calibração isolada e freeze criptográfico (`frozen.json` + SHA-256).
4. Avaliação final com trava atômica de abertura única (`final_opened.json`), IC bootstrap pareado e simulação não-causal de orçamento de contatos.
5. Scoring mensal sem rótulo (`labels_used=False`) e exportação/reconciliação do modelo estrela para Power BI (`outputs/demo/bi/`).

### Comandos adicionais

```bash
# Suíte automatizada de testes (contratos, anti-leakage, métricas, CLI e BI)
python -m unittest discover -s tests -v

# CLI por estágio
nbo synthetic-all --out outputs/demo-cli
python scripts/verify_bi.py outputs/demo-cli/bi

# Opcional: habilitar modelos de árvore (C1 LightGBM, C2 XGBoost), SHAP e MLflow
python -m pip install -e ".[models]"
nbo synthetic-all --out outputs/demo-trees --models B0,B1,B2,B2_possession,C1,C2 --tracking
```

---

## Execução com Dados Reais da Competição (Santander)

Por restrições de licença do Kaggle, os arquivos brutos **não são versionados** neste repositório:
1. Aceite as regras da competição em https://www.kaggle.com/competitions/santander-product-recommendation/data.
2. Salve `train_ver2.csv` e `test_ver2.csv` localmente em `data/raw/` (diretório ignorado pelo `.gitignore`).
3. Gere e valide o manifesto SHA-256 antes da ingestão:

```bash
python scripts/generate_manifest.py --raw-dir data/raw --out data/raw/manifest.json
```

Para execução distribuída em **PySpark + Delta Lake / Databricks**, instale `python -m pip install -e ".[spark]"` (ver compatibilidade Python/Java em [docs/ADRs/ADR-002-runtime-and-profiles.md](docs/ADRs/ADR-002-runtime-and-profiles.md)) e utilize os perfis [configs/dev.yml](configs/dev.yml), [configs/full.yml](configs/full.yml) e o bundle [databricks.yml](databricks.yml).

---

## Arquitetura e Estrutura do Repositório

```text
banking-crm-next-best-offer/
├── configs/                 # Protocolo temporal selado e perfis (smoke, dev, full)
├── src/nbo/                 # Pacote Python modular
│   ├── contracts.py         # Elegibilidade, labels consecutivos, atrito e validação A2
│   ├── ingest.py            # Manifesto SHA-256, Bronze/Silver/Quarantine e idempotência
│   ├── spark_prepare.py     # Transformações PySpark/Spark SQL + bounded_to_pandas
│   ├── features.py          # Features point-in-time (1/3/6m) e coocorrência train-only
│   ├── labels.py            # Splits temporais selados e folds expansivos
│   ├── baselines.py         # B0, B1, B2 One-vs-Rest e ProbabilityCalibrator isolado
│   ├── train.py             # Treino justo, ablação B2_possession, C1/C2 e MLflow
│   ├── score.py             # Batch scoring serving-safe (sem leitura de labels)
│   ├── ranking.py           # Ranking determinístico Top-K (score DESC, product_id ASC)
│   ├── metrics.py           # MAP@K, Recall, Precision, NDCG, PR/ROC-AUC, bootstrap, budget
│   ├── monitoring.py        # PSI (bins do treino), missingness drift e cobertura
│   ├── explain.py           # SHAP TreeExplainer (raw_margin, background train-only)
│   ├── export.py            # Exportador Power BI estrela (bloqueia IDs reais)
│   └── pipeline.py          # CLI unificada `nbo` com freeze SHA-256 e trava atômica
├── scripts/                 # Scripts executáveis (run_pipeline, generate_manifest, verify_bi)
├── sql/                     # DDLs de referência Bronze/Silver (Delta Lake)
├── powerbi/                 # Modelo estrela (model.md) e medidas DAX com HASONEVALUE
├── databricks.yml           # Databricks Declarative Automation Bundle + resources/jobs.yml
├── tests/                   # 38 testes (unit, temporal anti-leakage e integration opt-in)
└── docs/                    # ADRs, DATA_CARD, MODEL_CARD, runbook, STATUS e interview_case
```

---

## Documentação e Governança
- **Status real de cada etapa**: [docs/STATUS.md](docs/STATUS.md)
- **Decisões arquiteturais (ADRs)**: [ADR-001](docs/ADRs/ADR-001-temporal-contract-and-splits.md), [ADR-002](docs/ADRs/ADR-002-runtime-and-profiles.md), [ADR-003](docs/ADRs/ADR-003-medallion-and-gold-schemas.md)
- **Cartões de governança**: [docs/DATA_CARD.md](docs/DATA_CARD.md) e [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- **Operação e rollback**: [docs/runbook.md](docs/runbook.md)
- **Power BI**: [powerbi/model.md](powerbi/model.md) e [powerbi/measures.dax](powerbi/measures.dax)
