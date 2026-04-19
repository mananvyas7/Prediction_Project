import yfinance as yf

# Download Nifty data up to today
df = yf.download( start="2013-01-01", end="2025-06-18")  # Adjusted end date

df.to_csv("nifty_data_till_today.csv")
