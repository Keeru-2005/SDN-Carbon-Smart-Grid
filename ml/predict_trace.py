import pickle
import pandas as pd
from utils import load_data, time_series_split, FEATURES


def main():

    df = load_data()

    train, val, test = time_series_split(df)

    with open("models/random_forest.pkl", "rb") as f:
        model = pickle.load(f)

    X_test = test[FEATURES]

    preds = model.predict(X_test)

    output = pd.DataFrame({
        "Datetime (UTC)": test["Datetime (UTC)"],
        "predicted_carbon": preds
    })

    output.to_csv("outputs/predictions.csv", index=False)

    print("Prediction trace saved")


if __name__ == "__main__":
    main()