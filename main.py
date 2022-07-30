"""Energy Consumption forecasting pipeline."""

from src.data_utils import load_time_series, create_lag_features, train_test_split_ts
from src.model import Forecaster


def main():
    df = load_time_series("data/timeseries.csv")
    df = create_lag_features(df, "value")

    train_df, test_df = train_test_split_ts(df)
    feature_cols = [c for c in df.columns if c != "value"]

    forecaster = Forecaster()
    forecaster.train(train_df[feature_cols], train_df["value"])
    results = forecaster.evaluate(test_df[feature_cols], test_df["value"])

    print(f"MAE: {results['mae']:.2f}")
    print(f"RMSE: {results['rmse']:.2f}")
    print(f"MAPE: {results['mape']:.1f}%")


if __name__ == "__main__":
    main()
