# Data Card — Banking CRM: Next Best Offer (NBO)

## 1. Identificação e Proveniência
- **Benchmark alvo**: [Santander Product Recommendation (Kaggle)](https://www.kaggle.com/competitions/santander-product-recommendation/data).
- **Status atual dos dados reais**: baixados em 21/12/2026 pelo proprietário da conta, após aceite das regras da competição, para `data/raw/` (gitignored); `train_ver2.csv` com SHA-256 `51f919f6cc7145b2…` no `manifest.json`. Em 24/12/2026 o mesmo arquivo foi copiado para um Volume privado do Unity Catalog (Databricks Free Edition) com o mesmo SHA-256. Nenhum CSV da competição é versionado ou redistribuído neste repositório.
- **Aviso do organizador**: os registros da competição **não representam a base real de clientes do Santander Espanha** nem devem ser generalizados para clientes de nenhum outro banco.
- **Dados sintéticos (`SYNTHETIC_SMOKE_ONLY`)**: usados exclusivamente para testes de infraestrutura, contratos e anti-leakage (`src/nbo/synthetic.py`: 300 clientes `SYN-0000`..`SYN-0299`, 8 produtos fictícios `P0`..`P7`, lacunas mensais, dropouts e estados `NULL` controlados por seed).

## 2. Granularidade, Schema e Contrato Temporal
- **Chave primária (Silver)**: `(customer_id, as_of_month)` única após normalização para o primeiro dia do mês.
- **Catálogo oficial (24 produtos)**: `ind_ahor_fin_ult1` até `ind_recibo_ult1` definidos em `src/nbo/contracts.py`.
- **Regras de nulidade**: valores ausentes (`NULL`), linhas faltantes ou lacunas mensais **nunca são convertidos em 0**.
- **Elegibilidade de benchmark vs elegibilidade comercial**: produto é candidato em $t$ se e somente se `state(c, p, t) == 0`. Não substitui elegibilidade creditícia, suitability, consentimento ou compliance real.
- **Qualidade (Quarantine)**: chaves nulas/duplicadas, datas inválidas ou indicadores fora de `{0, 1, NULL}` vão para quarentena com fail-fast (`DataQualityError`) acima de `max_quarantine_rate`.

## 3. Protocolo Temporal Pré-Registrado (`src/nbo/configs/protocol.yml`)
- **Treino**: `target_month` de `2015-02` a `2016-01`
- **Validação expansiva**: `2016-02` e `2016-03`
- **Calibração isolada**: `2016-04` (população natural)
- **Teste final selado**: `2016-05` (trava atômica `open("x")` de abertura única)
- **Scoring sem rótulo**: `2016-06` (snapshot de maio; `test_ver2.csv` não contém labels e não entra como teste nem feature)

## 4. Riscos, Viés e Privacidade (LGPD)
- **Viés de atrito**: a avaliação offline exige follow-up observável em $t+1$; a diferença entre clientes ativos em $t$ e observáveis em $t+1$ é reportada explicitamente em `attrition_report.csv`.
- **Minimização**: variáveis demográficas (idade, sexo, renda, região) não entram no baseline comportamental.
- **Isolamento no BI**: nenhum identificador individual real é exportado para Power BI; a tabela `SyntheticCustomerDemo.csv` bloqueia por código qualquer ID fora do prefixo `SYN-*`.
- **Sem certificação legal**: este Data Card documenta boas práticas de portfólio e não substitui auditoria jurídica/LGPD formal.
