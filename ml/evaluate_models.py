import pickle
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from utils import load_data, time_series_split, FEATURES, TARGET


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def persistence_baseline(df):
    return df["Carbon intensity gCO₂eq/kWh (direct)"]


def arima_forecast(train_series, test_len):
    model = ARIMA(train_series, order=(3,1,1))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=test_len)
    return forecast
# def arima_rolling_forecast(train_series, test_series):

#     history = list(train_series)
#     predictions = []

#     for t in range(len(test_series)):

#         model = ARIMA(history, order=(2,1,2))
#         model_fit = model.fit()

#         yhat = model_fit.forecast(steps=1)[0]
#         predictions.append(yhat)

#         # update history with actual value
#         history.append(test_series.iloc[t])

#     return predictions


def main():

    df = load_data()
    train, val, test = time_series_split(df)

    X_test = test[FEATURES]
    y_test = test[TARGET]
    ARIMA_TEST_SIZE = 200

    test_arima = test.iloc[:ARIMA_TEST_SIZE]
    # Random Forest
    with open("models/random_forest.pkl", "rb") as f:
        rf = pickle.load(f)

    rf_pred = rf.predict(X_test)

    # Persistence
    pers_pred = persistence_baseline(test)

    # ARIMA
#     arima_pred = arima_rolling_forecast(
#     train["Carbon intensity gCO₂eq/kWh (direct)"],
#     test["Carbon intensity gCO₂eq/kWh (direct)"]
# )
    arima_pred = arima_forecast(
        train["Carbon intensity gCO₂eq/kWh (direct)"],
        len(test)
    )

    with open("models/xgboost.pkl", "rb") as f:
        xgb = pickle.load(f)

    xgb_pred = xgb.predict(X_test)

    x_mae, x_rmse, x_r2 = evaluate(y_test, xgb_pred)

    # Evaluate
    rf_mae, rf_rmse, rf_r2 = evaluate(y_test, rf_pred)
    p_mae, p_rmse, p_r2 = evaluate(y_test, pers_pred)
    a_mae, a_rmse, a_r2 = evaluate(y_test, arima_pred)

    results = pd.DataFrame({
        "Model": ["Persistence", "ARIMA", "RandomForest", "XGBoost"],
        "MAE": [p_mae, a_mae, rf_mae, x_mae],
        "RMSE": [p_rmse, a_rmse, rf_rmse, x_rmse],
        "R2": [p_r2, a_r2, rf_r2, x_r2]
    })

    results.to_csv("outputs/metrics.csv", index=False)
    print(results)


if __name__ == "__main__":
    main()