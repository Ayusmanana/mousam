import os
import joblib
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from train import load_features, get_feature_columns, CITIES

MODELS_DIR = "models"


# same settings that we tested in train.py and evaluate.py
def build_temperature_model():
    return RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3,
                                 random_state=42, n_jobs=-1)


def build_rain_model():
    return RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3,
                                  class_weight="balanced", random_state=42, n_jobs=-1)


def train_and_save(city):
    df = load_features(city)
    features = get_feature_columns(df)

    temp_model = build_temperature_model()
    temp_model.fit(df[features], df["target_temp_max"])

    rain_model = build_rain_model()
    rain_model.fit(df[features], df["target_rain"])

    bundle = {
        "city": city,
        "features": features,
        "temp_model": temp_model,
        "rain_model": rain_model,
        "trained_days": len(df),
        "data_until": str(df["date"].max().date()),
    }

    path = f"{MODELS_DIR}/{city.lower()}_models.pkl"
    joblib.dump(bundle, path, compress=3)

    size_mb = os.path.getsize(path) / 1_000_000
    print(f"{city}: trained on {len(df)} days, saved to {path} ({size_mb:.1f} MB)")
    return path, df, features


def test_saved_model(path, df, features):
    bundle = joblib.load(path)

    latest = df.tail(1)
    temp = bundle["temp_model"].predict(latest[features])[0]
    rain_chance = bundle["rain_model"].predict_proba(latest[features])[0][1]

    day = latest["date"].iloc[0].date()
    print(f"  test: using data from {day}, the model predicts for the next day")
    print(f"    max temp   : {temp:.1f} C")
    print(f"    rain chance: {rain_chance * 100:.0f}%")


if __name__ == "__main__":
    os.makedirs(MODELS_DIR, exist_ok=True)

    for city in CITIES:
        path, df, features = train_and_save(city)
        test_saved_model(path, df, features)
        print()