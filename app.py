import os
import sys

from flask import Flask, jsonify, render_template

# let app.py use the code inside the src folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from predictor import CITIES, find_city, predict_tomorrow

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html", cities=list(CITIES))


@app.route("/api/predict/<city_name>")
def api_predict(city_name):
    city = find_city(city_name)
    if city is None:
        return jsonify({"error": f"Unknown city: {city_name}"}), 404

    try:
        return jsonify(predict_tomorrow(city))
    except Exception as e:
        print("Prediction failed:", e)
        return jsonify({"error": "Could not fetch live weather. Please try again."}), 502


if __name__ == "__main__":
    app.run(debug=True)