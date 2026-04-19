import pandas as pd
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.metrics import CrossEntropy
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
import warnings

warnings.filterwarnings("ignore")
pl.seed_everything(42)

def load_and_preprocess_data(path):
    df = pd.read_csv(path, parse_dates=['Date'])
    print("\n🔍 Original shape:", df.shape)

    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df = df.dropna(subset=["Date", "Close"])

    # Ensure numeric conversion
    numeric_cols = [
        'Close', 'High', 'Low', 'Open', 'Volume', 'SMA_20', 'SMA_50',
        'RSI_14', 'MACD', 'Momentum_10', 'Volatility_5D', 'USD_INR',
        'Sentiment_Score', 'FinBERT_Negative', 'FinBERT_Neutral', 'FinBERT_Positive'
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Fill missing values
    for col in numeric_cols:
        if col in df.columns:
            df[col].fillna(df[col].mean(), inplace=True)

    # Target generation
    df["Nifty_1D_Return"] = df["Close"].pct_change() * 100
    df["Target_Label"] = (df["Nifty_1D_Return"] > 0).astype(int)
    df["Nifty_1D_Return"] = df["Nifty_1D_Return"].fillna(0)

    # Time and group
    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days.astype(int)
    df["group_id"] = 0

    # Ensure categorical types
    for cat_col in ['Event_Type', 'Event_Region']:
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype(str)

    keep_cols = [
        'Date', 'time_idx', 'group_id', 'Target_Label',
        'Close', 'Open', 'High', 'Low', 'Volume', 'SMA_20', 'SMA_50', 'RSI_14', 'MACD',
        'Momentum_10', 'Volatility_5D', 'USD_INR', 'Sentiment_Score',
        'FinBERT_Negative', 'FinBERT_Neutral', 'FinBERT_Positive',
        'Nifty_1D_Return', 'Event_Type', 'Event_Region'
    ]
    df = df[keep_cols].dropna()
    print("✅ Cleaned and balanced data loaded:", df.shape)
    return df

def create_dataloaders(df):
    max_encoder_length = 30
    max_prediction_length = 1
    val_size = 100

    train_df = df[:-val_size]
    val_df = df[-val_size:]

    training = TimeSeriesDataSet(
        train_df,
        time_idx="time_idx",
        target="Target_Label",
        group_ids=["group_id"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        static_categoricals=[],
        static_reals=[],
        time_varying_known_categoricals=[],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_categoricals=["Event_Type", "Event_Region"],
        time_varying_unknown_reals=[
            'Close', 'Open', 'High', 'Low', 'Volume', 'SMA_20', 'SMA_50',
            'RSI_14', 'MACD', 'Momentum_10', 'Volatility_5D', 'USD_INR',
            'Sentiment_Score', 'FinBERT_Negative', 'FinBERT_Neutral',
            'FinBERT_Positive', 'Nifty_1D_Return'
        ],
        add_relative_time_idx=True,
        add_target_scales=False,
        add_encoder_length=True,
        allow_missing_timesteps=True,
    )

    validation = TimeSeriesDataSet.from_dataset(training, val_df, stop_randomization=True)
    train_loader = training.to_dataloader(train=True, batch_size=64, num_workers=0)
    val_loader = validation.to_dataloader(train=False, batch_size=64, num_workers=0)

    return train_loader, val_loader, training

def main():
    df = load_and_preprocess_data("master_dataset_with_finbert.csv")
    train_loader, val_loader, training = create_dataloaders(df)

    logger = TensorBoardLogger("lightning_logs", name="tft_model")
    early_stop = EarlyStopping(monitor="val_loss", patience=5)
    lr_monitor = LearningRateMonitor()

    model = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=1e-3,
        hidden_size=64,
        attention_head_size=4,
        dropout=0.1,
        output_size=2,
        loss=CrossEntropy(),
        log_interval=10,
        logging_metrics=[],
    )

    trainer = pl.Trainer(
        max_epochs=50,
        callbacks=[early_stop, lr_monitor],
        logger=logger,
        gradient_clip_val=0.1,
        log_every_n_steps=10,
        enable_progress_bar=True,
        accelerator="cpu"
    )

    print("\n🚀 Training started...")
    trainer.fit(model, train_loader, val_loader)
    print("\n✅ Training complete!")

    # Evaluation
    model.eval()
    y_true, y_pred = [], []
    for batch in val_loader:
        x, y = batch
        out = model(x)
        preds = torch.argmax(out.prediction, dim=-1).cpu().numpy()
        labels = y[0].cpu().numpy()
        y_true.extend(labels)
        y_pred.extend(preds)

    acc = accuracy_score(y_true, y_pred)
    print(f"\n✅ Validation Accuracy: {acc * 100:.2f}%")
    print("\n🔢 Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    main()
