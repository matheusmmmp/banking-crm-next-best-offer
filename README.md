# Banking CRM — Next Best Offer

Projeto independente de portfólio de Matheus Pereira, direcionado a competências de modelagem de CRM. Objetivo: recomendar novos produtos bancários com base em histórico mensal, sem confundir propensão com impacto causal. Não é projeto do Bradesco nem sistema bancário de produção.

## Status
Starter local v0.1: contratos de elegibilidade e labels, MAP@7, ranking determinístico, smoke sintético (popularidade e regressão logística), testes e configuração de CI. Implementações de Databricks/PySpark/Delta, LightGBM/XGBoost, MLflow, SHAP, Power BI e benchmark Santander são próximas etapas dirigidas pelo prompt, não funcionalidades validadas. Ver docs/STATUS.md.

## Começar
```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m nbo.smoke
```
Resultados de smoke são sintéticos; o único objetivo é testar o caminho local. Para dados reais de competição, aceite regras e baixe pelo Kaggle, mantenha-os privados. Nunca adicione CSVs/tokens ao Git.

## Entrega para Gemini
Abra PROMPT_GEMINI_NBO.md e GEMINI.md na raiz; Gemini CLI deve ler o contexto automaticamente. Para Gemini chat, anexe o prompt e o ZIP ou arquivos de especificação, peça implementação incremental e não permita que invente execuções. Drive serve de handoff. Veja docs/PROJETO.md e docs/REFERENCIAS.md. 

## Git
O pacote inclui código versionável; GitHub deve ser privado inicialmente. Se o remoto ainda não existir, crie com o usuário autorizado e configure origin, então push -u origin main. Nunca publique dataset ou segredos. A configuração de GitHub Actions é fornecida, sem afirmar execução remota.

### Restaurar o repositório com histórico
Extraia o pacote e use `git clone banking-crm-next-best-offer.bundle banking-crm-next-best-offer-local`.
Para enviar ao GitHub, crie um remoto **privado vazio** na sua conta e, no clone, execute `git remote set-url origin <URL_DO_REPOSITORIO>` e `git push -u origin main`. O arquivo bundle conserva o commit inicial e não contém CSVs.
