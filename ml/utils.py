import pandas as pd

DATA_PATH = "../data/processed/carbon_processed.csv"

FEATURES = [
    "hour",
    "day",
    "month",
    "day_of_week",
    "Carbon intensity gCO₂eq/kWh (direct)",
    "Renewable energy percentage (RE%)",
    "Carbon-free energy percentage (CFE%)"
]

TARGET = "carbon_next_hour"


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def time_series_split(df, train_ratio=0.7, val_ratio=0.15):

    n = len(df)

    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = df.iloc[:train_end]
    val = df.iloc[train_end:val_end]
    test = df.iloc[val_end:]

    return train, val, test