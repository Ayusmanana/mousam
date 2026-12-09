from datetime import date, timedelta

import joblib
import pandas as pd

from fetch_data import CITIES, FORECAST_URL, fetch_weather
from explore_data import clean_data
from features import add_features

MODELS_DIR = "models"
RECENT_DAYS = 14

# models are loaded once and kept in memory
_loaded_models = {}


def find_city(name):
    # lets the URL use any capitalisation: puri, Puri, PURI
    for city in CITIES:
        if city.lower() == name.lower():
            return city
    return None


def load_models(city):
    if city not in _loaded_models:
        _loaded_models[city] = joblib.load(f"{MODELS_DIR}/{city.lower()}_models.pkl")
    return _loaded_models[city]


def get_recent_weather(city):
    lat, lon = CITIES[city]
    today = date.today()
    start = today - timedelta(days=RECENT_DAYS)

    df = fetch_weather(lat, lon, start, today, api_url=FORECAST_URL)
    if df is None:
        raise RuntimeError("Could not get recent weather from Open-Meteo")

    df["date"] = pd.to_datetime(df["date"])
    return clean_data(df)


def predict_tomorrow(city):
    models = load_models(city)
    features = models["features"]

    recent = get_recent_weather(city)
    with_features = add_features(recent).dropna()
    latest = with_features.tail(1)
    X = latest[features]

    temp = float(models["temp_model"].predict(X)[0])
    rain_chance = float(models["rain_model"].predict_proba(X)[0][1])

    today = latest.iloc[0]
    importance = pd.Series(models["rain_model"].feature_importances_, index=features)
    top_factors = importance.sort_values(ascending=False).head(5)

    last_week = recent.tail(7)

    return {
        "city": city,
        "based_on": str(today["date"].date()),
        "prediction_for": str((today["date"] + timedelta(days=1)).date()),
        "temp_max": round(temp, 1),
        "rain_chance": round(rain_chance * 100),
        "will_rain": rain_chance >= 0.5,
        "today": {
            "temp_max": round(float(today["temp_max"]), 1),
            "temp_min": round(float(today["temp_min"]), 1),
            "humidity": round(float(today["humidity"])),
            "rain": round(float(today["rain"]), 1),
            "wind_speed": round(float(today["wind_speed"]), 1),
            "pressure": round(float(today["pressure"]), 1),
        },
        "last_week": {
            "dates": [d.strftime("%d %b") for d in last_week["date"]],
            "temp_max": [round(float(t), 1) for t in last_week["temp_max"]],
            "rain": [round(float(r), 1) for r in last_week["rain"]],
        },
        "top_factors": [
            {"name": name, "weight": round(float(w) * 100, 1)}
            for name, w in top_factors.items()
        ],
    }


if __name__ == "__main__":
    from pprint import pprint
    pprint(predict_tomorrow("Puri"))