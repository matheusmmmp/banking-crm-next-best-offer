# Banking CRM — Next Best Offer (NBO)

Pipeline mensal de **Next Best Offer** bancário: a cada fechamento de mês $t$, ordena para cada cliente até 7 produtos que ele ainda não tem, pela propensão de contratá-los em $t+1$. Projeto independente de portfólio sobre o benchmark público [Santander Product Recommendation](https://www.kaggle.com/competitions/santander-product-recommendation/data) (24 produtos, snapshots mensais de 2015-01 a 2016-05). Não usa dados nem sistemas de nenhum banco real.

## Em resumo

| Pergunta | Resposta |
|---|---|
| **Problema** | Quais produtos oferecer a cada cliente no próximo ciclo de campanha, com orçamento de contato limitado. |
| **Saída** | Top-7 por cliente e mês, com score calibrado e desempate determinístico. |
| **Métrica principal** | MAP@7 (clientes sem nova compra ficam no denominador). Também Recall/NDCG@K, PR-AUC, Brier, ECE e captura por orçamento de contato (1/5/10/20 % da base). |
| **Modelos** | Popularidade (`B0`), popularidade por segmento (`B1`), regressão logística por produto (`B2`), ablação só com posse (`B2_possession`), LightGBM (`C1`) e XGBoost (`C2`). |
| **Resultado** | No teste de 2016-05, logística e XGBoost ficam 27 % a 30 % acima da popularidade em MAP@7 (amostra de 2 % dos clientes; detalhes abaixo). |
| **Validação** | Temporal: treino até 2016-01, validação expansiva em 2016-02/03, calibração em 2016-04, teste final em 2016-05 aberto uma vez só. |
| **O que não mede** | Efeito causal da oferta nem ROI. Isso exige experimento com grupo controle (ver *Limitações*). |

## Resultados no Santander (amostra de 2 % dos clientes)

Run `real_20261221`: perfil `local-competition`, amostra fixa por hash de 19.371 clientes (histórico completo de cada um, 17 meses), seed 42, commit `27619c0`. Teste final em 2016-05 aberto uma única vez, depois do congelamento dos modelos. Os artefatos ficam em `outputs/` (não versionado) e se reproduzem com os comandos de *Como rodar*.

| Modelo | MAP@7 validação (média 2016-02/03) | MAP@7 teste 2016-05 | Ganho sobre `B0` no teste (IC 95 % bootstrap pareado) |
|---|---:|---:|---:|
| `B0` popularidade | 0,0235 | 0,0191 | — |
| `B1` popularidade por segmento | 0,0263 | 0,0215 | +0,0024 [0,0018; 0,0029] |
| `B2` logística por produto | 0,0288 | **0,0248** | +0,0058 [0,0049; 0,0067] |
| `B2_possession` (só posse/recência) | 0,0285 | 0,0236 | +0,0046 [0,0038; 0,0055] |
| `C1` LightGBM | 0,0240 | 0,0207 | +0,0016 [0,0006; 0,0024] |
| `C2` XGBoost (escolhido na validação) | **0,0291** | 0,0242 | +0,0051 [0,0042; 0,0060] |

O teste tem 18.777 clientes observáveis; só 545 (2,9 %) compraram algum produto novo em 2016-05, por isso os valores absolutos de MAP@7 são baixos (clientes sem compra contam como zero).

**Leitura:**
- Modelos comportamentais superam a popularidade em cerca de 27 % a 30 % de MAP@7, com intervalos que não incluem zero.
- `C2` foi escolhido na validação, como manda o protocolo; no teste, `B2` ficou 0,0007 acima, diferença menor que a largura dos intervalos. Na prática, uma logística por produto empata com o XGBoost: é o candidato mais simples para operar.
- A ablação mostra que as janelas de 1/3/6 meses e a coocorrência somam pouco (+0,0012) sobre posse e recência.
- `C1` (LightGBM) ficou abaixo de `C2` com as mesmas features e os mesmos hiperparâmetros fixos (100 árvores, profundidade 5, sem tuning). A causa não foi investigada.

**Orçamento de contato (não causal).** Uma oferta por cliente, com o modelo `C2`: contatando os 10 % de clientes de maior score, a oferta principal teria sido contratada em 16,1 % dos casos (303 de 1.877), contra 2,2 % (408 de 18.777) quando a oferta principal do `C2` é feita a todos os clientes — 7,4 vezes isso. Os 2,2 % são a taxa de acerto da 1ª oferta do `C2` na base toda, não a taxa de compra: 2,9 % dos clientes (545) compraram algum produto, mas nem sempre o da 1ª oferta. Isso mede ordenação de propensão; não diz quantas dessas compras a oferta causaria (ver *Limitações*).

Testes de contrato e infraestrutura continuam rodando sobre dados sintéticos (`python scripts/run_pipeline.py`), cujo gerador não tem sinal além da popularidade; essas métricas não servem para comparar modelos.

## Decisões que importam em CRM

- **Candidato ≠ alvo.** Quem é elegível no mês $t$ (produto ainda não possuído, só dados até $t$) é definido sem olhar $t+1$. Assim o scoring em produção usa a mesma regra da avaliação, e a perda de clientes entre $t$ e $t+1$ é reportada à parte em vez de enviesar a amostra.
- **Lacuna não é zero.** Mês faltante ou produto nulo nunca vira "não possui": só meses consecutivos geram rótulo.
- **Sem vazamento.** Janelas de 1/3/6 meses são de calendário; imputação, segmentos e coocorrência são ajustados só no treino de cada fold; testes automatizados mostram que acrescentar meses futuros não altera os candidatos, as features nem as coortes do passado. Scores não entram nesse teste: são função das features e do modelo treinado só com o passado.
- **Baselines primeiro.** Todo modelo é comparado com popularidade na mesma população e com IC bootstrap pareado por cliente.
- **Probabilidade calibrada.** Calibração ajustada num mês separado (2016-04). Na run `real_20261221` ela é Platt global (`per_product=False`): uma função monótona única para todos os produtos, que deixa o score na escala de probabilidade sem mudar a ordem das ofertas. Não torna produtos raros e comuns comparáveis entre si; isso exigiria calibração por produto, que não foi usada.
- **Operação.** Monitoramento mensal com PSI e drift de nulos, export em modelo estrela para Power BI (MAP@K agregado como soma/contagem, nunca média de médias) e job Databricks em YAML.

## Limitações

- Propensão alta não é efeito da oferta: muitos clientes comprariam sem contato. Para medir ganho real seria preciso um teste A/B randomizado por cliente, com grupo de controle, limite de contatos e análise por intenção de tratar.
- O benchmark não tem margem, custo de canal, elegibilidade de crédito, suitability nem consentimento — itens obrigatórios antes de qualquer uso real.
- Resultados em amostra de 2 % dos clientes, rodada em pandas local; o caminho Spark/Delta para a base completa está escrito, mas não foi executado.
- Hiperparâmetros dos modelos de árvore são fixos; não houve tuning.
- Databricks e Power BI estão especificados (bundle, DAX, modelo estrela), mas não foram executados em workspace nem em `.pbix`.

## Como rodar

Requisitos: Python ≥ 3.10.

```bash
git clone https://github.com/matheusmmmp/banking-crm-next-best-offer.git
cd banking-crm-next-best-offer
python -m pip install -e .
python scripts/run_pipeline.py              # ponta a ponta em dados sintéticos
python -m unittest discover -s tests -v     # testes de Spark/Delta e MLflow só rodam com as dependências
```

Modelos de árvore, SHAP e MLflow: `python -m pip install -e ".[models]"` e
`nbo synthetic-all --out outputs/demo-trees --models B0,B1,B2,B2_possession,C1,C2 --tracking`.

**Dados reais.** Os CSVs da competição não são versionados (licença do Kaggle). Aceite as regras da competição, salve `train_ver2.csv` e `test_ver2.csv` em `data/raw/` e gere o manifesto:

```bash
python scripts/generate_manifest.py --raw-dir data/raw --out data/raw/manifest.json
```

Treino, teste final (abre uma única vez) e scoring locais sobre a amostra:

```bash
nbo train    --profile local-competition --out outputs/real_run --models B0,B1,B2,B2_possession,C1,C2
nbo evaluate --profile local-competition --out outputs/real_run --open-final-test
nbo score    --profile local-competition --out outputs/real_run
```

### Databricks e nuvem

O mesmo CLI roda em Databricks ([ADR-004](docs/ADRs/ADR-004-portabilidade-databricks-cloud.md)). Os perfis ficam dentro do pacote ([src/nbo/configs/](src/nbo/configs/)), e `--out` aceita pasta local, Volume do Unity Catalog (`/Volumes/...`) ou URL fsspec (`abfss://`, `s3://`, `gs://`; extra `[cloud]`).

| Etapa | Local (pandas) | Databricks / Spark (`databricks-repro`, `databricks-dev`) |
|---|---|---|
| `ingest` | manifesto SHA-256 | Bronze → Silver + Quarentena em Delta, idempotente por arquivo |
| `prepare` | — (Gold em memória) | Gold point-in-time em Delta, idempotente por versão de dados |
| `train` / `score` | CSV amostrado | Silver amostrada (mesmo hash e mesma `data_version` do pandas) |
| `--tracking --register` | MLflow com SQLite na pasta da run | MLflow do workspace, modelo em `catalog.schema.nbo_ranker`, sem alias |

Dois targets no [databricks.yml](databricks.yml), com os mesmos jobs `ingest → prepare → train` e `score`. O host vem do perfil do CLI (`--profile`), nunca do arquivo.

| Target | Compute | Estado |
|---|---|---|
| `dev` | Free Edition, serverless (ambiente 3, Python 3.12) — [resources/jobs.yml](resources/jobs.yml) | `validate` e `deploy` rodaram em 24/12/2026; `ingest` e `prepare` PASS (mesma `data_version` e 276.102 linhas da run `real_20261221`); `train` sem memória (compute do Free Edition não é redimensionável) |
| `azure` | Azure Databricks, job cluster clássico single-node (padrão `Standard_E4ds_v5`, 32 GB; DBR 17.3 LTS) — [resources/jobs_azure.yml](resources/jobs_azure.yml) | NOT RUN: sem workspace |

```bash
python -m pip install -e ".[spark,models]"
databricks bundle deploy -t dev --profile <perfil> --var git_commit=$(git rev-parse --short HEAD)
databricks bundle run nbo_ingest_prepare_train -t dev --profile <perfil>
# Azure: -t azure --profile <perfil-azure> --var catalog=<catálogo> [--var node_type_id=...]
```

O CSV autorizado e o `manifest.json` vão em `/Volumes/<catalog>/<schema>/nbo/raw/`. O perfil `databricks-repro` usa a mesma amostra de 2 % da run `real_20261221`; nenhum job abre o teste de 2016-05 nem define o alias `champion`. Os testes do caminho Spark/Delta rodam no job `spark-delta` do CI (Linux), porque Spark local no Windows exige `winutils.exe`.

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
├── pipeline.py       # CLI `nbo`
├── storage.py        # local, /Volumes ou fsspec (abfss/s3/gs)
├── spark_stages.py   # ingest/prepare em Delta e coleta da Silver
├── tracking.py       # ambiente da run, MLflow pyfunc e registro
└── configs/          # perfis e protocolo (vão no wheel)
sql/  powerbi/  scripts/  tests/  docs/
```

Documentação: [STATUS](docs/STATUS.md) · [Model Card](docs/MODEL_CARD.md) · [Data Card](docs/DATA_CARD.md) · [Runbook](docs/runbook.md) · ADRs [001](docs/ADRs/ADR-001-temporal-contract-and-splits.md), [002](docs/ADRs/ADR-002-runtime-and-profiles.md), [003](docs/ADRs/ADR-003-medallion-and-gold-schemas.md), [004](docs/ADRs/ADR-004-portabilidade-databricks-cloud.md) · [Power BI](powerbi/model.md)
