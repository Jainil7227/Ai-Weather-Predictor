# ⚡ AI-Powered Energy Consumption Forecasting

> Forecast electricity usage in homes and buildings using AI to support smart cities and climate tech.

---

## Overview

This project builds an end-to-end AI system that predicts hourly electricity consumption using a **Multi-Layer Perceptron (MLP) Regressor**. It covers the full ML lifecycle:

| Stage | What happens |
|---|---|
| **Data Generation** | Synthetic 2-year smart-grid log with realistic hourly, daily, and seasonal patterns |
| **Feature Engineering** | Hour-of-day (cyclical encoding), day-of-week, month, weekend flag |
| **Model Training** | MLP Regressor with early stopping; evaluated with MAE, RMSE, R² |
| **Serving** | Flask REST API + interactive web dashboard |

---

## Project Structure

```
Susuti Project/
├── data/
│   ├── energy.csv            # Training dataset (generated)
│   ├── energy_trend.png      # Trend visualisation (generated)
│   ├── predictions.png       # Actual vs Predicted (generated)
│   └── hourly_avg.png        # Average load by hour (generated)
│
├── models/
│   ├── energy_forecast_model.pkl   # Trained MLP model
│   ├── scaler.pkl                  # Feature StandardScaler
│   └── features.pkl                # Feature column names
│
├── templates/
│   └── index.html            # Web dashboard (Bootstrap 5 + Chart.js)
│
├── static/
│   └── style.css             # Dashboard styling
│
├── generate_data.py          # Synthetic dataset generator
├── train_model.py            # Training pipeline
├── app.py                    # Flask web app & REST API
├── run_project.py            # One-click setup + launch
└── requirements.txt          # Python dependencies
```

---

## Quick Start

### Option A — One-click (recommended)

```bash
python run_project.py
```

This single command will:
1. Install all dependencies
2. Generate synthetic energy data
3. Train the model and save artefacts
4. Launch the dashboard at **http://127.0.0.1:5000**

---

### Option B — Step by step

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data  (skip if you have a real energy.csv)
python generate_data.py

# 3. Train the model
python train_model.py

# 4. Start the Flask app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

---

## REST API Reference

All endpoints return JSON.

### `POST /predict`
Predict energy consumption for a specific hour and day.

**Request body:**
```json
{
  "hour":  14,
  "day":    2,
  "month":  6
}
```

| Field | Type | Range | Description |
|---|---|---|---|
| `hour` | int | 0 – 23 | Hour of the day |
| `day` | int | 0 – 6 | Day of week (0 = Monday) |
| `month` | int | 1 – 12 | Month (default: 6) |

**Response:**
```json
{
  "predicted_energy": 312.45,
  "unit": "kWh",
  "input": {
    "hour": 14,
    "day": "Wednesday",
    "month": "June"
  }
}
```

---

### `GET /forecast?day=2&month=6`
Returns the full 24-hour hourly forecast for a given day and month.

**Response (excerpt):**
```json
{
  "day": "Wednesday",
  "month": "June",
  "total_daily": 6842.10,
  "peak_hour": 10,
  "min_hour": 3,
  "forecast": [
    { "hour": 0, "label": "00:00", "predicted_energy": 121.30 },
    ...
  ]
}
```

---

### `GET /weekly-forecast?month=6`
Returns a 7-day summary (daily totals, averages, peak, off-peak).

---

### `GET /health`
Returns model load status.

---

## Using the Web Dashboard

| Section | Description |
|---|---|
| **KPI Cards** | Live current prediction, daily total, peak/off-peak hours |
| **Forecast Controls** | Select hour, day, month → click Generate |
| **24-Hour Chart** | Animated line chart of hourly predictions |
| **Weekly Bar Chart** | Weekday vs weekend energy contrast |
| **Weekly Table** | Sortable breakdown with efficiency indicator |
| **API Tester** | Edit JSON and call `/predict` from the browser |

---

## Model Details

| Parameter | Value |
|---|---|
| Algorithm | MLPRegressor (scikit-learn) |
| Architecture | 128 → 64 → 32 (ReLU) |
| Optimizer | Adam |
| Early stopping | Yes (patience = 20 epochs) |
| Train / Test split | 80 / 20 (chronological, no shuffle) |
| Features | `hour`, `day_of_week`, `month`, `is_weekend`, `hour_sin`, `hour_cos` |
| Target | Hourly energy consumption (kWh) |

---

## Real-World Impact

- Google saved **40 %** of data-centre cooling energy using AI.
- Global AI energy-forecasting market projected to reach **$60 Billion by 2030**.
- **70 %** of India's power loss is attributed to poor forecasting.
- Engineers with AI + energy domain knowledge earn **30 – 50 % more** than typical data scientists.
- The U.S. Department of Energy has funded over **$100 million** in AI energy R&D.

---

## Companies Hiring in This Domain

**Product-based:** Google · Microsoft · Tesla · Siemens · Schneider Electric · GE · ABB · Honeywell  
**Service-based:** TCS · Infosys · Wipro · Accenture · Capgemini · Deloitte  
**Energy sector:** Tata Power · Enel · ENGIE · Shell Energy · National Grid

---

## License

MIT — free to use, modify, and distribute.
