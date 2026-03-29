# ml/preprocess.py

import pandas as pd
import os

RAW_PATH = "../data/raw/carbon_raw.csv"
PROCESSED_PATH = "../data/processed/carbon_processed.csv"

def load_data():
    # Use utf-8 first. If it errors, switch to encoding="latin1"
    df = pd.read_csv(RAW_PATH, encoding="utf-8")
    return df

def clean_data(df):

    # 1️⃣ Convert datetime
    df["Datetime (UTC)"] = pd.to_datetime(
        df["Datetime (UTC)"],
        format="%Y-%m-%d %H:%M:%S"
    )

    # 2️⃣ Extract time features
    df["hour"] = df["Datetime (UTC)"].dt.hour
    df["day"] = df["Datetime (UTC)"].dt.day
    df["month"] = df["Datetime (UTC)"].dt.month
    df["day_of_week"] = df["Datetime (UTC)"].dt.dayofweek

    # 3️⃣ Create next-hour prediction target
    df["carbon_next_hour"] = df["Carbon intensity gCO₂eq/kWh (direct)"].shift(-1)

    # 4️⃣ Keep only required columns
    df = df[[
        "Datetime (UTC)",
        "hour",
        "day",
        "month",
        "day_of_week",
        "Carbon intensity gCO₂eq/kWh (direct)",
        "Renewable energy percentage (RE%)",
        "Carbon-free energy percentage (CFE%)",
        "carbon_next_hour"
    ]]

    # 5️⃣ Drop missing values
    df = df.dropna()

    return df

def save_data(df):
    os.makedirs("../data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH, index=False)
    print("✅ Processed data saved at:", PROCESSED_PATH)

if __name__ == "__main__":
    df = load_data()
    df_clean = clean_data(df)
    save_data(df_clean)
