import requests
import pandas as pd
from datetime import date, timedelta

# Puri, Bhubaneswar -> (latitude, longitude)
CITIES = {
    "Puri": (19.8135, 85.8312),
    "Bhubaneswar": (20.2961, 85.8245),
}

API_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# weather values we want for each day
DAILY_VARIABLES = [
    "temperature_2m_max",
    "temperature_2m_min",
    "temperature_2m_mean",
    "precipitation_sum",
    "rain_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_max",
    "pressure_msl_mean",
    "cloud_cover_mean",
]

def fetch_weather(latitude, longitude, start_date, end_date, api_url=API_URL):
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": ",".join(DAILY_VARIABLES),
        "timezone": "Asia/Kolkata",
    }

    response = requests.get(api_url, params=params, timeout=60)

    if response.status_code != 200:
        print("Request failed with status", response.status_code)
        print(response.text)
        return None

    data = response.json()
    df = pd.DataFrame(data["daily"])

    # shorter column names are easier to work with later
    df = df.rename(columns={
        "time": "date",
        "temperature_2m_max": "temp_max",
        "temperature_2m_min": "temp_min",
        "temperature_2m_mean": "temp_mean",
        "precipitation_sum": "precipitation",
        "rain_sum": "rain",
        "relative_humidity_2m_mean": "humidity",
        "wind_speed_10m_max": "wind_speed",
        "pressure_msl_mean": "pressure",
        "cloud_cover_mean": "cloud_cover",
    })
    return df

#the main program (loops over both cities)

if __name__ == "__main__":
    # archive data is a few days behind, so end one week before today
    end = date.today() - timedelta(days=7)
    start = end - timedelta(days=10 * 365)

    for city, (lat, lon) in CITIES.items():
        print(f"Downloading {city} weather from {start} to {end} ...")
        weather = fetch_weather(lat, lon, start, end)

        if weather is None:
            continue

        file_path = f"data/{city.lower()}_weather.csv"
        weather.to_csv(file_path, index=False)
        print(f"Saved {len(weather)} days to {file_path}")
        print(weather.head(3))
        print()