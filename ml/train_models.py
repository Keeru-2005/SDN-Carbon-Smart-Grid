import pandas as pd
import pickle
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
from utils import load_data, time_series_split, FEATURES, TARGET
from xgboost import XGBRegressor

def train_random_forest(X, y):

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )

    model.fit(X, y)

    return model


def train_arima(series):

    model = ARIMA(series, order=(3,1,1))
    model_fit = model.fit()

    return model_fit
def train_xgboost(X, y):

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=6,
        random_state=42
    )

    model.fit(X, y)
    return model

def main():

    df = load_data()

    train, val, test = time_series_split(df)

    X_train = train[FEATURES]
    y_train = train[TARGET]

    print("Training Random Forest...")

    rf = train_random_forest(X_train, y_train)

    with open("models/random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)

    print("Random Forest saved")

    print("Training ARIMA...")

    arima = train_arima(train["Carbon intensity gCO₂eq/kWh (direct)"])

    with open("models/arima.pkl", "wb") as f:
        pickle.dump(arima, f)

    print("ARIMA saved")
    print("Training XGBoost...")

    xgb = train_xgboost(X_train, y_train)

    with open("models/xgboost.pkl", "wb") as f:
        pickle.dump(xgb, f)

    print("XGBoost saved")

if __name__ == "__main__":
    main()