# ADR-004: Portabilidade para Databricks e nuvem (storage, Spark/Delta, MLflow)

- **Status**: Aprovado (porte E0–E4)
- **Data**: 2026-12-23
- **Responsável**: Matheus Pereira

## Contexto
O pipeline rodava só em pandas local (run `real_20261221`). O `databricks.yml` e o `resources/jobs.yml` existiam, mas o job chamava `train --profile databricks-dev`, que lançava `NotImplementedError`; `ingest` só gerava o manifesto e `prepare` não existia. As configs ficavam fora do pacote e eram achadas por `Path(__file__).parents[2]`, o que quebra num wheel instalado.

## Decisão
1. **Configs dentro do pacote** (`src/nbo/configs/*.yml`, `package-data`). Caminhos relativos são ancorados em `NBO_PROJECT_ROOT`, na raiz do checkout (instalação editável) ou no diretório atual (wheel). `${VAR}` e `${VAR:-padrão}` são expandidos só quando o caminho é usado.
2. **Storage por URL** (`nbo.storage.RunStore`): o diretório da run pode ser pasta local, Volume do Unity Catalog (`/Volumes/...`, caminho POSIX) ou URL fsspec (`abfss://`, `s3://`, `gs://`). Com URL, a etapa trabalha numa cópia local e envia ao destino no fim. O selo do teste final (`final_opened.json`) é criado **no destino** antes de qualquer rótulo de teste ser lido.
3. **Spark faz Bronze → Silver → Gold; a modelagem continua em pandas.** `ingest` grava Bronze (com `source_file`, `source_sha256`, `ingest_ts`, `ingest_run_id`, `source_row`), Silver e Quarentena em Delta, com `replaceWhere` por arquivo. `prepare` grava o Gold por versão de dados. Treino, avaliação e scoring coletam a Silver amostrada (com limite de linhas e memória) e usam a **mesma** implementação de features em pandas. Treinar sobre o Gold Spark e pontuar com features pandas criaria divergência treino/serviço; o Gold Spark fica para BI e feature tables, conferido pelos testes de paridade.
4. **Mesma amostra nos dois motores.** O sorteio por cliente usa `sha256(f"{salt}:{id}")[:8] % 10000 < int(f*10000)` em pandas e em Spark, e a `data_version` tem a mesma fórmula. O perfil `databricks-repro` usa a amostra de 2 % da `real_20261221`. Uma run nele é verificação de portabilidade, não seleção de modelo: o teste de 2016-05 já foi aberto.
5. **MLflow.** Toda run grava `environment.json` (Python, plataforma, versões, distribuições, commit e `git_dirty`) e um resumo dele no `frozen.json`. Com `--tracking`, o candidato vai como `pyfunc` (modelo + calibrador congelado) com assinatura; com `--register`, é registrado no Unity Catalog (`catalog.schema.nbo_ranker`) ou no registro SQLite local, **sem alias**. A promoção a `champion` continua manual.
6. **Jobs serverless** recebem parâmetros, não variáveis de ambiente: o CLI aceita `--env CHAVE=VALOR`. Nenhum job abre o teste final nem tem agendamento.

## Consequências
- O mesmo comando `nbo` roda local, em wheel fora do checkout e em job Databricks.
- O perfil `full` (base completa) ainda não treina: coletar 13,6 M linhas para pandas excede o limite de memória de propósito. Treino distribuído fica fora deste porte.
- Spark local no Windows exige `winutils.exe` (Hadoop); os testes Spark rodam no job `spark-delta` do CI (Linux) ou no Databricks.
- `databricks bundle validate`/deploy ainda não foram executados num workspace.

## Atualização 2026-12-24: Free Edition e target `azure`

- Free Edition (target `dev`): o ambiente serverless 2 é Python 3.11 e não instala `xgboost==3.4.1`/`shap==0.54.1` (sem wheels 3.11); passou para o ambiente 3 (Python 3.12). `ingest` e `prepare` rodaram e reproduzem a amostra da run `real_20261221`; `train` estourou a memória duas vezes, como na máquina local. O compute do Free Edition é best-effort e não aceita tamanho.
- Decisão: o treino vai para Azure Databricks num job cluster clássico single-node com memória alta (variável `node_type_id`, padrão `Standard_E4ds_v5`, 4 vCPU / 32 GB, dentro da cota de 4 vCPU de assinatura nova), DBR 17.3 LTS (Python 3.12). O código de treino não muda; não há redução de memória.
- Os jobs ficam por target (`targets.<t>.resources`) em `resources/jobs.yml` (dev) e `resources/jobs_azure.yml` (azure), para que cada workspace receba só o compute que suporta.

