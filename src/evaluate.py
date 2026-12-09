import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, f1_score, ConfusionMatrixDisplay

from train import load_features, split_by_time, get_feature_columns, CITIES

FIGURES_DIR = "outputs/figures"
MODEL_NAMES = ["Linear model", "Random Forest", "Gradient Boosting"]


def make_temperature_models():
    return [
        LinearRegression(),
        RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=3,
                              random_state=42, n_jobs=-1),
        HistGradientBoostingRegressor(random_state=42),
    ]


def make_rain_models():
    return [
        make_pipeline(StandardScaler(),
                      LogisticRegression(max_iter=1000, class_weight="balanced")),
        RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=3,
                               class_weight="balanced", random_state=42, n_jobs=-1),
        HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    ]


def compare_models(train, test, features):
    rows = []
    trained = {}

    for name, temp_model, rain_model in zip(MODEL_NAMES,
                                            make_temperature_models(),
                                            make_rain_models()):
        temp_model.fit(train[features], train["target_temp_max"])
        temp_pred = temp_model.predict(test[features])

        rain_model.fit(train[features], train["target_rain"])
        rain_pred = rain_model.predict(test[features])

        rows.append({
            "Model": name,
            "Temp MAE (C)": round(mean_absolute_error(test["target_temp_max"], temp_pred), 3),
            "Rain F1": round(f1_score(test["target_rain"], rain_pred), 3),
        })
        trained[name] = (temp_model, rain_model)

    return pd.DataFrame(rows), trained


def plot_predictions(city, test, temp_model, features, days=90):
    recent = test.tail(days)
    predicted = temp_model.predict(recent[features])

    plt.figure(figsize=(12, 5))
    plt.plot(recent["date"], recent["target_temp_max"], label="Actual", linewidth=2)
    plt.plot(recent["date"], predicted, label="Predicted", linestyle="--")
    plt.title(f"{city}: Predicted vs Actual Max Temperature (last {days} days)")
    plt.xlabel("Date")
    plt.ylabel("Temperature (°C)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/{city.lower()}_predicted_vs_actual.png", dpi=150)
    plt.close()


def plot_feature_importance(city, temp_model, rain_model, features, top_n=10):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, model, title in zip(axes,
                                [temp_model, rain_model],
                                ["Temperature model", "Rain model"]):
        importance = pd.Series(model.feature_importances_, index=features)
        top = importance.sort_values().tail(top_n)
        ax.barh(top.index, top.values)
        ax.set_title(f"{city}: {title}")
        ax.set_xlabel("Importance")

    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/{city.lower()}_feature_importance.png", dpi=150)
    plt.close()


def plot_confusion(city, test, rain_model, features):
    predicted = rain_model.predict(test[features])

    ConfusionMatrixDisplay.from_predictions(
        test["target_rain"], predicted,
        display_labels=["No rain", "Rain"],
        cmap="Blues",
    )
    plt.title(f"{city}: Rain Prediction Results")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/{city.lower()}_confusion_matrix.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIGURES_DIR, exist_ok=True)
    all_results = []

    for city in CITIES:
        df = load_features(city)
        train, test = split_by_time(df)
        features = get_feature_columns(df)

        table, trained = compare_models(train, test, features)
        print(f"========== {city} ==========")
        print(table.to_string(index=False))
        print()

        rf_temp, rf_rain = trained["Random Forest"]
        plot_predictions(city, test, rf_temp, features)
        plot_feature_importance(city, rf_temp, rf_rain, features)
        plot_confusion(city, test, rf_rain, features)

        table.insert(0, "City", city)
        all_results.append(table)

    pd.concat(all_results).to_csv("outputs/model_comparison.csv", index=False)
    print("Comparison saved to outputs/model_comparison.csv")
    print(f"Graphs saved in {FIGURES_DIR}")