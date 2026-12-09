# Mousam - AI-Based Weather Prediction System
# Mousam

Next-day weather prediction for **Puri** and **Bhubaneswar**, Odisha, using machine learning on ten years of daily weather data.

*Mousam* means "weather". The app predicts tomorrow's maximum temperature and the chance of rain, and shows the forecast on a small website with day and night themes.

![Mousam, day theme](docs/screenshots/light.png)
![Mousam, night theme](docs/screenshots/dark.png)

## What it does

- Downloads 10 years of daily weather for both cities from the Open-Meteo archive
- Cleans the data and builds features from recent days: lags, rolling averages, pressure change and season
- Trains Random Forest models for tomorrow's maximum temperature (regression) and rain or no rain (classification)
- Serves live predictions through a Flask API, using the latest weather from the Open-Meteo forecast API
- Shows tomorrow's forecast, today's readings, the past week and the model's test accuracy on one page

## Results

Tested on the most recent two years of data, which the models never saw during training.
The baseline is a simple guess: *tomorrow will be the same as today*.

| City | Temperature error (MAE) | Baseline | Rain F1 score | Baseline |
|---|---|---|---|---|
| Puri | 0.83 °C | 0.90 °C | 0.80 | 0.76 |
| Bhubaneswar | 1.02 °C | 1.13 °C | 0.82 | 0.78 |

I also compared Random Forest with a linear model and Gradient Boosting (`src/evaluate.py`).
All three scored within 0.02 of each other, so I kept Random Forest. It was consistently near the top,
and it gives rain probabilities and feature importance, which the app uses.

## How it works

1. `src/fetch_data.py` downloads daily weather from Open-Meteo
2. `src/explore_data.py` checks and cleans the data and draws comparison graphs
3. `src/features.py` builds the features and the next-day targets
4. `src/train.py` trains and tests the models using a time-based 80/20 split
5. `src/evaluate.py` compares three algorithms and saves evaluation graphs
6. `src/save_models.py` retrains on all data and saves the final models
7. `app.py` runs the Flask server; `src/predictor.py` makes live predictions

## Tech stack

Python, pandas, NumPy, scikit-learn, Matplotlib, Flask, HTML, CSS, JavaScript (no chart library; the chart is drawn as SVG).

## Project structure

```
mousam/
├── app.py              Flask server
├── src/                data, training and prediction code
├── templates/          HTML page
├── static/             CSS and JavaScript
├── models/             saved models (.pkl)
├── data/               downloaded and processed data
├── outputs/            graphs and model comparison
└── docs/screenshots/   images for this README
```

## Run it locally

```
git clone https://github.com/Ayusmanana/mousam.git
cd mousam
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 in a browser.

To rebuild everything from fresh data:

```
python src/fetch_data.py
python src/explore_data.py
python src/features.py
python src/train.py
python src/evaluate.py
python src/save_models.py
```

## Limitations

- The models only use past weather from a single point in each city. Professional forecasts also use physics simulations, satellites and data from surrounding regions.
- Daily weather changes slowly, so the "same as today" baseline is already strong, especially for rain during the monsoon.
- Training data comes from the Open-Meteo archive, while live predictions use the Open-Meteo forecast API. The two sources can differ slightly.

## Future work

- Add data from neighbouring locations and the Bay of Bengal
- Predict several days ahead
- Deploy the app online

## Author

**Ayusman Rath**, MCA, ITER (SOA University)

Weather data: [Open-Meteo](https://open-meteo.com/)