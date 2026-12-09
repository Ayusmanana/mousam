import numpy as np
import pandas as pd

CITIES = ["Puri", "Bhubaneswar"]
RAINY_DAY_MM = 2.5


def add_features(df):
    df = df.copy()

    # season: turn the day of the year into a point on a circle,
    # so 31 Dec and 1 Jan end up close to each other
    day_of_year = df["date"].dt.day_of_year
    df["day_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    df["day_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    # what happened in the last few days
    for lag in [1, 2, 3]:
        df[f"temp_max_lag{lag}"] = df["temp_max"].shift(lag)
        df[f"rain_lag{lag}"] = df["rain"].shift(lag)
    df["humidity_lag1"] = df["humidity"].shift(1)

    # short-term trends
    df["temp_max_avg3"] = df["temp_max"].rolling(3).mean()
    df["temp_max_avg7"] = df["temp_max"].rolling(7).mean()
    df["rain_sum7"] = df["rain"].rolling(7).sum()
    df["humidity_avg3"] = df["humidity"].rolling(3).mean()

    # changes and differences
    df["pressure_change"] = df["pressure"].diff()
    df["temp_range"] = df["temp_max"] - df["temp_min"]

    return df

def add_targets(df):
    df = df.copy()

    # what we want to predict: tomorrow's values
    df["target_temp_max"] = df["temp_max"].shift(-1)
    df["target_rain"] = (df["rain"].shift(-1) >= RAINY_DAY_MM).astype(int)

    return df


if __name__ == "__main__":
    for city in CITIES:
        df = pd.read_csv(f"data/{city.lower()}_clean.csv", parse_dates=["date"])

        df = add_features(df)
        df = add_targets(df)

        rows_before = len(df)
        df = df.dropna().reset_index(drop=True)

        out_path = f"data/{city.lower()}_features.csv"
        df.to_csv(out_path, index=False)

        rainy_percent = df["target_rain"].mean() * 100
        print(f"{city}:")
        print(f"  {rows_before} rows -> {len(df)} rows after removing incomplete ones")
        print(f"  {df.shape[1]} columns")
        print(f"  rainy next-days: {rainy_percent:.1f}%")
        print(f"  saved to {out_path}")
        print()