import pandas as pd
import yfinance as yf

# -----------------------------
# Load Nifty Technical Indicator Data
# -----------------------------
nifty = pd.read_csv("nifty_data_with_indicators.csv", parse_dates=["Date"])
print(f"✅ Nifty data shape: {nifty.shape}")
print(f"✅ Nifty columns: {nifty.columns.tolist()}")

# -----------------------------
# Download USD/INR Exchange Rate
# -----------------------------
usd_inr = yf.download("USDINR=X", start="2013-01-01")
usd_inr = usd_inr.reset_index()

# Flatten multi-index columns if present
if isinstance(usd_inr.columns, pd.MultiIndex):
    usd_inr.columns = ["_".join(col).strip("_") for col in usd_inr.columns.values]

# Rename Close column properly
if "Close" in usd_inr.columns:
    usd_inr = usd_inr[["Date", "Close"]].rename(columns={"Close": "USD_INR"})
elif "Close_USDINR=X" in usd_inr.columns:
    usd_inr = usd_inr[["Date", "Close_USDINR=X"]].rename(columns={"Close_USDINR=X": "USD_INR"})
else:
    print("❌ Couldn't find Close price column for USDINR")
    print("Available columns:", usd_inr.columns)
    exit()

print(f"✅ USD/INR shape: {usd_inr.shape}")
print(f"✅ USD/INR columns: {usd_inr.columns.tolist()}")

# -----------------------------
# Merge Nifty and USD/INR
# -----------------------------
merged = pd.merge(nifty, usd_inr, on="Date", how="left")
print(f"🔗 After merging USD/INR: {merged.shape}")

# -----------------------------
# Load Event + Sentiment Dataset
# -----------------------------
events = pd.read_csv("dataset_sentiments.csv", parse_dates=["Date"])
print(f"📰 Events data shape: {events.shape}")
print(f"📰 Events columns: {events.columns.tolist()}")

# -----------------------------
# Merge with Events and Sentiments
# -----------------------------
merged = pd.merge(merged, events, on="Date", how="left")

# Fill missing event/sentiment values
merged["Event_Type"] = merged.get("Event_Type", pd.Series(["None"] * len(merged))).fillna("None")
merged["Event_Region"] = merged.get("Event_Region", pd.Series(["None"] * len(merged))).fillna("None")
merged["Event_Headline"] = merged.get("Event_Headline", pd.Series(["No Event"] * len(merged))).fillna("No Event")
merged["Sentiment_Score"] = merged.get("Sentiment_Score", pd.Series([0.0] * len(merged))).fillna(0.0)

# -----------------------------
# Save Final Master Dataset
# -----------------------------
merged.to_csv("master_dataset.csv", index=False)
print("✅ master_dataset.csv saved successfully.")
