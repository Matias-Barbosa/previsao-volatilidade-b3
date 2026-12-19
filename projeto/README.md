# Previsão de volatilidade de ativos da B3: GARCH vs ML

Projeto Integrador (UTFPR, Especialização em Ciência de Dados) — foco técnico (artigo).

## Como rodar (na sua máquina)

```bash
pip install -r requirements.txt
python baixar_dados.py      # baixa PETR4, VALE3, ITUB4 e IBOV em data/*.csv (precisa de internet)
python pipeline.py          # ~5 a 10 min; gera resultados/ e atualiza artigo/auto e artigo/figuras
```

Rode sempre da pasta raiz do projeto (onde estão `pipeline.py` e `data/`).

## O que o pipeline faz

* retorno log diário (%); alvo = retorno² do dia seguinte
* validação walk-forward (janela expansiva, reestimação a cada 21 pregões, teste a partir de 2022-01-01)
* modelos: média móvel 22d, EWMA, GARCH(1,1)-t, GJR-GARCH(1,1)-t, HAR (OLS), Random Forest, XGBoost
* métricas: MSE, MAE, QLIKE e teste de Diebold-Mariano contra o GARCH(1,1)

## Saídas

* `resultados/resumo.json` e `resultados/metricas.csv`: números finais
* `resultados/previsoes_<ativo>.csv`: previsão de cada modelo por dia
* `artigo/auto/*.tex` (tabelas e macros) e `artigo/figuras/*.pdf`: entram sozinhos no artigo

## Artigo

Suba a pasta `artigo/` no Overleaf (compilador pdfLaTeX, arquivo principal `main.tex`).
Trechos em vermelho `[...]` são pendências a preencher/remover antes de entregar.

## Observação sobre os dados

Os CSVs usados no artigo vieram do endpoint de histórico diário do Yahoo Finance (extraídos pelo navegador), com OHLC
multiplicado pelo fator `fechamento ajustado / fechamento` — o mesmo ajuste que `baixar_dados.py` faz com `auto_adjust=True`.
Período: 05/01/2010 a 18/12/2026. Teste: 04/01/2022 a 18/12/2026 (1.239 previsões por ativo).
