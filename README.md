# Banking CRM — Next Best Offer

Projeto independente de portfólio de Matheus Pereira, direcionado a competências de modelagem de CRM. Objetivo: recomendar novos produtos bancários com base em histórico mensal, sem confundir propensão com impacto causal. Não é projeto do Bradesco nem sistema bancário de produção.

## Status
Etapas **E0 + E1 concluídas localmente** (v0.2.0): contratos de elegibilidade/labels separados, ranking determinístico validado (A2), suíte completa de métricas de ranking/binárias/bootstrap/orçamento não-causal (A4), fixture sintética com edge cases e testes anti-leakage (A3), manifesto SHA-256 + quarantine + escrita idempotente local (`local_pandas_fallback`), ADRs iniciais e perfis `configs/{smoke,dev,full}.yml`. Execuções reais em **Databricks/PySpark/Delta**, download dos dados **Santander**, **LightGBM/XGBoost/MLflow/SHAP**, **Power BI** e **CI remoto** permanecem pendentes/bloqueadas. Ver [docs/STATUS.md](docs/STATUS.md) e [docs/BACKLOG.md](docs/BACKLOG.md).

## Começar
```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m nbo.smoke
nbo synthetic-all --out outputs/demo-001
python scripts/verify_bi.py outputs/demo-001/bi
```
Resultados de smoke e `synthetic-all` são exclusivamente sintéticos (`SYNTHETIC_SMOKE_ONLY`); o único objetivo é testar o pipeline local de ponta a ponta. Para dados reais de competição, aceite regras e baixe pelo Kaggle em `data/raw/`, mantenha-os privados e valide o manifesto SHA-256 (`python scripts/generate_manifest.py`). Nunca adicione CSVs/tokens ao Git.

## Entrega para Gemini
Abra PROMPT_GEMINI_NBO.md e GEMINI.md na raiz; Gemini CLI deve ler o contexto automaticamente. Para Gemini chat, anexe o prompt e o ZIP ou arquivos de especificação, peça implementação incremental e não permita que invente execuções. Drive serve de handoff. Veja docs/PROJETO.md e docs/REFERENCIAS.md. 

## Git
O pacote inclui código versionável; GitHub deve ser privado inicialmente. Se o remoto ainda não existir, crie com o usuário autorizado e configure origin, então push -u origin main. Nunca publique dataset ou segredos. A configuração de GitHub Actions é fornecida, sem afirmar execução remota.

### Restaurar o repositório com histórico
Extraia o pacote e use `git clone banking-crm-next-best-offer.bundle banking-crm-next-best-offer-local`.
Para enviar ao GitHub, crie um remoto **privado vazio** na sua conta e, no clone, execute `git remote set-url origin <URL_DO_REPOSITORIO>` e `git push -u origin main`. O arquivo bundle conserva o commit inicial e não contém CSVs.
