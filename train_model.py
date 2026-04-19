import pandas as pd
import numpy as np
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import NaNLabelEncoder
from sklearn.preprocessing import LabelEncoder
import warnings
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

pl.seed_everything(42)

def load_and_preprocess_data(path):
    df = pd.read_csv("master_dataset_with_finbert.csv", parse_dates=['Date'])
    print("🔍 Missing values before dropna():\n", df.isnull().sum())
    df = df.dropna()
    print("✅ Rows after dropna:", len(df))
    df = df.sort_values("Date")

    df["time_idx"] = (df["Date"] - df["Date"].min()).dt.days
    df["group_id"] = 0  # Single group

    for col in ['High', 'Low', 'Open', 'Volume']:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df.dropna(inplace=True)
    print("✅ Data Check:\n", df.dtypes)
    print("📊 Dataset size:", df.shape)
    return df

def create_dataloaders(df):
    max_encoder_length = 30
    max_prediction_length = 1

    training = TimeSeriesDataSet(
        df[lambda x: x.time_idx < x.time_idx.max() - max_prediction_length],
        time_idx="time_idx",
        target="Target_Label",
        group_ids=["group_id"],
        max_encoder_length=max_encoder_length,
        max_prediction_length=max_prediction_length,
        static_categoricals=[],
        static_reals=[],
        time_varying_known_categoricals=[],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_categoricals=[],
        time_varying_unknown_reals=[
            "Close", "High", "Low", "Open", "Volume",
            "SMA_20", "SMA_50", "RSI_14", "MACD", "Momentum_10",
            "Volatility_5D", "USD_INR",
            "Sentiment_Score", "FinBERT_Negative", "FinBERT_Neutral", "FinBERT_Positive",
            "Nifty_1D_Return"
        ],
        target_normalizer=NaNLabelEncoder(),
        add_relative_time_idx=True,
        add_target_scales=True,
        add_encoder_length=True,
    )

    val = TimeSeriesDataSet.from_dataset(training, df, predict=True, stop_randomization=True)

    batch_size = 64
    train_dataloader = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dataloader = val.to_dataloader(train=False, batch_size=batch_size, num_workers=0)

    return train_dataloader, val_dataloader, training

def main():
    df = load_and_preprocess_data("processed_dataset.csv")
    train_dataloader, val_dataloader, training = create_dataloaders(df)

    tft = TemporalFusionTransformer.from_dataset(
        training,
        learning_rate=0.03,
        hidden_size=8,
        attention_head_size=1,
        dropout=0.1,
        loss=torch.nn.CrossEntropyLoss(),
        output_size=3,
        log_interval=10,
        reduce_on_plateau_patience=4,
        log_prediction_params={"log_predictions": False},
    )

    trainer = pl.Trainer(
        max_epochs=20,
        gradient_clip_val=0.1,
        callbacks=[
            EarlyStopping(monitor="val_loss", patience=5, mode="min"),
            LearningRateMonitor(logging_interval='epoch'),
        ],
        enable_model_summary=True,
        enable_checkpointing=False,
        log_every_n_steps=50,
        enable_progress_bar=True,
        accelerator="cpu"
    )

    trainer.fit(tft, train_dataloaders=train_dataloader, val_dataloaders=val_dataloader)

if __name__ == "__main__":
    main()
