"""Baixa preços diários (OHLCV ajustados) da B3 via Yahoo Finance e salva em data/*.csv.

Uso:  python baixar_dados.py
Rode na sua máquina (precisa de internet). Gera um CSV por ativo.
"""
from pathlib import Path
import datetime as dt
import pandas as pd
import yfinance as yf

ATIVOS = {            # nome do arquivo -> ticker no Yahoo Finance
    "PETR4": "PETR4.SA",
    "VALE3": "VALE3.SA",
    "ITUB4": "ITUB4.SA",
    "IBOV": "^BVSP",
}
INICIO = "2010-01-01"
FIM = (dt.date.today() + dt.timedelta(days=1)).isoformat()

Path("data").mkdir(exist_ok=True)
for nome, ticker in ATIVOS.items():
    df = yf.download(ticker, start=INICIO, end=FIM, auto_adjust=True, progress=False)
    if df.empty:
        print(f"[ERRO] sem dados para {ticker}")
        continue
    if isinstance(df.columns, pd.MultiIndex):       # versões novas do yfinance
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df = df[(df.Low > 0) & (df.High >= df.Low) & (df.Close > 0)]
    df.index.name = "Date"
    df.to_csv(f"data/{nome}.csv")
    print(f"{nome:6s} {len(df):5d} pregões  {df.index.min().date()} -> {df.index.max().date()}")
