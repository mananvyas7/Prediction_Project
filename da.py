def load_and_preprocess_data(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    print("🔍 Original columns:", df.columns.tolist())

    # Step 1: Drop the first row if it contains non-numeric placeholders
    df = df[df["Date"].notna()].copy()

    # Step 2: Drop unnamed and useless columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.drop(columns=["Event_Type", "Event_Region"], errors='ignore')

    # Step 3: Convert necessary columns to numeric
    numeric_cols = ["Close", "High", "Low", "Open", "Volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Step 4: Drop rows with missing values
    df.dropna(subset=["Date", "Close"], inplace=True)

    # Step 5: Create return and label
    df["Nifty_1D_Return"] = df["Close"].pct_change() * 100
    df["Target_Label"] = (df["Nifty_1D_Return"] > 0).astype(int)

    # Step 6: Final dropna after feature engineering
    df.dropna(inplace=True)

    # Step 7: Add TFT-specific columns
    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days.astype(int)
    df["group_id"] = 0

    print("✅ Cleaned DataFrame shape:", df.shape)
    print("✅ Columns after cleaning:", df.columns.tolist())
    return df
