import os
import pandas as pd
import matplotlib.pyplot as plt

CITIES = ["Puri", "Bhubaneswar"]

# IMD (India Meteorological Department) counts a day as rainy
# if it gets 2.5 mm of rain or more
RAINY_DAY_MM = 2.5

FIGURES_DIR = "outputs/figures"


def load_city(city):
    path = f"data/{city.lower()}_weather.csv"
    df = pd.read_csv(path, parse_dates=["date"])
    return df


def check_data(city, df):
    print(f"========== {city} ==========")
    print("Rows, columns:", df.shape)
    print("From", df["date"].min().date(), "to", df["date"].max().date())

    print("\nMissing values in each column:")
    print(df.isnull().sum())

    print("\nSummary statistics:")
    print(df.drop(columns="date").describe().round(1))
    print()


def clean_data(df):
    # remove repeated dates, if any
    df = df.drop_duplicates(subset="date")

    # make sure days are in order, oldest first
    df = df.sort_values("date").reset_index(drop=True)

    # fill any gaps using the values from the days before and after
    numeric_cols = df.columns.drop("date")
    df[numeric_cols] = df[numeric_cols].interpolate(limit_direction="both")

    return df


def compare_cities(data):
    rows = []
    for city, df in data.items():
        years = len(df) / 365.25
        rows.append({
            "City": city,
            "Avg max temp (C)": df["temp_max"].mean(),
            "Hottest day (C)": df["temp_max"].max(),
            "Coldest night (C)": df["temp_min"].min(),
            "Avg humidity (%)": df["humidity"].mean(),
            "Rainy days / year": (df["rain"] >= RAINY_DAY_MM).sum() / years,
        })

    table = pd.DataFrame(rows).round(1)
    print("\n========== Puri vs Bhubaneswar ==========")
    print(table.to_string(index=False))


def plot_temperature(data):
    plt.figure(figsize=(12, 5))

    for city, df in data.items():
        # daily values are too noisy, so plot the average of each month
        monthly = df.set_index("date")["temp_max"].resample("ME").mean()
        plt.plot(monthly.index, monthly.values, marker="o", markersize=3, label=city)

    plt.title("Monthly Average Maximum Temperature")
    plt.xlabel("Month")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/temperature_trend.png", dpi=150)
    plt.close()


def plot_monthly_rain(data):
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    bar_width = 0.4

    plt.figure(figsize=(11, 5))

    for i, (city, df) in enumerate(data.items()):
        years = len(df) / 365.25
        rain_by_month = df.groupby(df["date"].dt.month)["rain"].sum() / years

        # shift bars left/right so the two cities sit side by side
        positions = rain_by_month.index + (i - 0.5) * bar_width
        plt.bar(positions, rain_by_month.values, width=bar_width, label=city)

    plt.xticks(range(1, 13), month_names)
    plt.title("Average Monthly Rainfall")
    plt.xlabel("Month")
    plt.ylabel("Rainfall (mm)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/monthly_rainfall.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)

    data = {}
    for city in CITIES:
        df = load_city(city)
        check_data(city, df)

        df = clean_data(df)
        df.to_csv(f"data/{city.lower()}_clean.csv", index=False)
        data[city] = df

    print("Cleaned files saved in the data folder.")
    compare_cities(data)
    plot_temperature(data)
    plot_monthly_rain(data)
    print(f"\nGraphs saved in {FIGURES_DIR}")