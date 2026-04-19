import yfinance as yf
import pandas as pd
import ta  # technical analysis library

df = yf.download("^NSEI", start="2013-01-01")
df.reset_index(inplace=True)

close = df['Close'].squeeze()

df['SMA_20'] = ta.trend.sma_indicator(close, window=20)
df['SMA_50'] = ta.trend.sma_indicator(close, window=50)
df['RSI_14'] = ta.momentum.rsi(close, window=14)

macd = ta.trend.MACD(close)
df['MACD'] = macd.macd()

df['Momentum_10'] = close.diff(10)
df['Volatility_5D'] = close.pct_change().rolling(window=5).std()

df.to_csv("nifty_data_with_indicators.csv", index=False)

print("Data downloaded and saved to nifty_data_with_indicators.csv")
