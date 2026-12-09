import pandas as pd
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

CITIES = ["Puri", "Bhubaneswar"]
RAINY_DAY_MM = 2.5
TEST_FRACTION = 0.2
TARGETS = ["target_temp_max", "target_rain"]


def load_features(city):
    return pd.read_csv(f"data/{city.lower()}_features.csv", parse_dates=["date"])


def split_by_time(df):
    # older days for training, newest days for testing (no shuffling)
    cut = int(len(df) * (1 - TEST_FRACTION))
    train = df.iloc[:cut]
    test = df.iloc[cut:]
    return train, test


def get_feature_columns(df):
    # every column except the date, the answers, and 'precipitation'
    # (precipitation is the same as rain in Odisha, so it would be counted twice)
    skip = ["date", "precipitation"] + TARGETS
    return [col for col in df.columns if col not in skip]


def train_temperature_model(train, test, features):
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[features], train["target_temp_max"])

    predicted = model.predict(test[features])
    actual = test["target_temp_max"]
    baseline = test["temp_max"]  # simple guess: tomorrow = today

    print("  Temperature model (tomorrow's max temp)")
    print(f"    MAE : {mean_absolute_error(actual, predicted):.2f} C"
          f"   (baseline {mean_absolute_error(actual, baseline):.2f} C)")
    print(f"    RMSE: {root_mean_squared_error(actual, predicted):.2f} C"
          f"   (baseline {root_mean_squared_error(actual, baseline):.2f} C)")
    print(f"    R2  : {r2_score(actual, predicted):.3f}")

    return model


def train_rain_model(train, test, features):
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train[features], train["target_rain"])

    predicted = model.predict(test[features])
    actual = test["target_rain"]
    baseline = (test["rain"] >= RAINY_DAY_MM).astype(int)  # rain tomorrow if raining today

    print("  Rain model (will it rain tomorrow?)")
    print(f"    Accuracy : {accuracy_score(actual, predicted):.3f}"
          f"   (baseline {accuracy_score(actual, baseline):.3f})")
    print(f"    Precision: {precision_score(actual, predicted, zero_division=0):.3f}")
    print(f"    Recall   : {recall_score(actual, predicted, zero_division=0):.3f}")
    print(f"    F1 score : {f1_score(actual, predicted, zero_division=0):.3f}"
          f"   (baseline {f1_score(actual, baseline, zero_division=0):.3f})")

    return model


if __name__ == "__main__":
    for city in CITIES:
        df = load_features(city)
        train, test = split_by_time(df)
        features = get_feature_columns(df)

        print(f"========== {city} ==========")
        print(f"  Training days: {len(train)}"
              f"  ({train['date'].min().date()} to {train['date'].max().date()})")
        print(f"  Testing days : {len(test)}"
              f"  ({test['date'].min().date()} to {test['date'].max().date()})")
        print(f"  Features used: {len(features)}")
        print()

        train_temperature_model(train, test, features)
        print()
        train_rain_model(train, test, features)
        print()