// readable names for the model's features
const FACTOR_NAMES = {
    temp_max: "Today's high",
    temp_min: "Today's low",
    temp_mean: "Average temperature",
    precipitation: "Today's precipitation",
    rain: "Today's rain",
    humidity: "Humidity",
    wind_speed: "Wind speed",
    pressure: "Air pressure",
    cloud_cover: "Cloud cover",
    day_sin: "Time of year",
    day_cos: "Time of year",
    temp_max_lag1: "Yesterday's high",
    temp_max_lag2: "High 2 days ago",
    temp_max_lag3: "High 3 days ago",
    rain_lag1: "Yesterday's rain",
    rain_lag2: "Rain 2 days ago",
    rain_lag3: "Rain 3 days ago",
    humidity_lag1: "Yesterday's humidity",
    temp_max_avg3: "3-day average high",
    temp_max_avg7: "7-day average high",
    rain_sum7: "Rain over the past week",
    humidity_avg3: "3-day average humidity",
    pressure_change: "Change in air pressure",
    temp_range: "Day-night temperature gap",
};

let lastWeek = null;

async function getJSON(url) {
    const response = await fetch(url);
    const data = await response.json();
    if (!response.ok) {
        throw new Error(data.error || "Request failed");
    }
    return data;
}

function formatDate(isoDate) {
    return new Date(isoDate).toLocaleDateString("en-IN", {
        weekday: "short",
        day: "numeric",
        month: "short",
    });
}

function setText(id, text) {
    document.getElementById(id).textContent = text;
}

function describeDay(temp, rainChance) {
    if (rainChance >= 70) return "Rain is likely. Keep an umbrella handy.";
    if (rainChance >= 40) return "Clouds may bring a few showers.";
    if (temp >= 38) return "A very hot, dry day.";
    if (temp >= 34) return "Hot and mostly dry.";
    if (temp <= 22) return "A cool day ahead.";
    return "A dry, pleasant day ahead.";
}

function renderForecast(data) {
    setText("forecast-date", formatDate(data.prediction_for));
    setText("temp-value", data.temp_max.toFixed(1));
    setText("rain-value", data.rain_chance);
    setText("verdict", describeDay(data.temp_max, data.rain_chance));

    const diff = data.temp_max - data.today.temp_max;
    let compare = "About the same as today";
    if (diff >= 0.3) compare = `${diff.toFixed(1)}° warmer than today`;
    if (diff <= -0.3) compare = `${Math.abs(diff).toFixed(1)}° cooler than today`;
    setText("compare", compare);

    // fill the rain gauge
    document.getElementById("gauge-fill").style.height = data.rain_chance + "%";
}

function renderReadings(today, basedOn) {
    setText("today-date", formatDate(basedOn));
    setText("r-max", today.temp_max.toFixed(1) + "°");
    setText("r-min", today.temp_min.toFixed(1) + "°");
    setText("r-humidity", today.humidity + "%");
    setText("r-rain", today.rain + " mm");
    setText("r-wind", today.wind_speed + " km/h");
    setText("r-pressure", Math.round(today.pressure) + " hPa");
}

function renderFactors(factors) {
    const top = factors[0].weight;
    const list = document.getElementById("factors");

    list.innerHTML = factors.map(f => `
        <li>
            <div class="factor-row">
                <span>${FACTOR_NAMES[f.name] || f.name}</span>
                <span class="muted">${f.weight}%</span>
            </div>
            <div class="factor-bar"><span style="width: ${(f.weight / top) * 100}%"></span></div>
        </li>
    `).join("");
}

function renderChart(week) {
    const box = document.getElementById("week-chart");
    const width = box.clientWidth || 600;
    const height = 220;
    const pad = { top: 28, right: 12, bottom: 30, left: 12 };

    const innerW = width - pad.left - pad.right;
    const innerH = height - pad.top - pad.bottom;
    const step = innerW / week.dates.length;
    const barWidth = step * 0.45;

    // convert a day number and a temperature into pixel positions
    const x = i => pad.left + step * i + step / 2;
    const tLow = Math.min(...week.temp_max) - 1;
    const tHigh = Math.max(...week.temp_max) + 1;
    const y = t => pad.top + innerH * (1 - (t - tLow) / (tHigh - tLow));
    const rainScale = Math.max(10, ...week.rain);

    let svg = `<svg viewBox="0 0 ${width} ${height}" width="100%" height="${height}">`;
    svg += `<line class="chart-axis" x1="${pad.left}" x2="${width - pad.right}"
                  y1="${pad.top + innerH}" y2="${pad.top + innerH}" />`;

    // rain bars
    week.rain.forEach((r, i) => {
        const h = innerH * (r / rainScale);
        svg += `<rect class="chart-bar" x="${x(i) - barWidth / 2}" y="${pad.top + innerH - h}"
                      width="${barWidth}" height="${h}" />`;
    });

    // temperature line
    const points = week.temp_max.map((t, i) => `${x(i)},${y(t)}`).join(" ");
    svg += `<polyline class="chart-line" points="${points}" />`;

    // dots, values and dates
    week.temp_max.forEach((t, i) => {
        svg += `<circle class="chart-dot" cx="${x(i)}" cy="${y(t)}" r="4" />`;
        svg += `<text class="chart-value" x="${x(i)}" y="${y(t) - 10}" text-anchor="middle">${Math.round(t)}°</text>`;
        svg += `<text class="chart-label" x="${x(i)}" y="${height - 8}" text-anchor="middle">${week.dates[i]}</text>`;
    });

    svg += `</svg>`;

    const totalRain = week.rain.reduce((a, b) => a + b, 0);
    const caption = totalRain === 0
        ? "Line: daily high (°C). No rain fell this week."
        : `Line: daily high (°C). Bars: rainfall, ${totalRain.toFixed(1)} mm in total.`;

    box.innerHTML = svg + `<p class="note">${caption}</p>`;
}

function renderMetrics(m) {
    const cards = [
        [`±${m.temp_mae.toFixed(2)}°C`, "Typical error in tomorrow's high"],
        [m.rain_f1.toFixed(2), "Rain prediction score (F1, out of 1)"],
        [m.trained_days.toLocaleString("en-IN"), "Days of weather the model learned from"],
    ];

    document.getElementById("metrics").innerHTML = cards.map(([value, label]) => `
        <div class="metric">
            <div class="metric-value">${value}</div>
            <div class="metric-label">${label}</div>
        </div>
    `).join("");
}

async function loadCity(city) {
    setText("verdict", "Loading forecast...");

    try {
        const [forecast, metrics] = await Promise.all([
            getJSON(`/api/predict/${city}`),
            getJSON(`/api/metrics/${city}`),
        ]);

        renderForecast(forecast);
        renderReadings(forecast.today, forecast.based_on);
        renderFactors(forecast.top_factors);
        lastWeek = forecast.last_week;
        renderChart(lastWeek);
        renderMetrics(metrics);
    } catch (error) {
        console.error(error);
        setText("verdict", "Couldn't load the forecast. Check your internet and try again.");
    }
}

// city buttons
document.querySelectorAll(".city-btn").forEach(button => {
    button.addEventListener("click", () => {
        document.querySelectorAll(".city-btn").forEach(b => b.classList.remove("active"));
        button.classList.add("active");
        loadCity(button.dataset.city);
    });
});

// redraw the chart if the window size changes
window.addEventListener("resize", () => {
    if (lastWeek) renderChart(lastWeek);
});

// first load
loadCity(document.querySelector(".city-btn.active").dataset.city);