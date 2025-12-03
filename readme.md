📈 Time Series Analysis — Airline Passenger Forecasting

This project demonstrates an end-to-end time series forecasting workflow using Python.
It covers decomposition, stationarity checks, smoothing, ARIMA/SARIMA modeling, and automated metric logging.
The pipeline is designed to be modular, configurable, and production-friendly.

🚀 Key Features

✔️ Seasonal Decomposition (Additive & Multiplicative)

✔️ Trend + Seasonality Visualization

✔️ Stationarity Check (ADF Test)

✔️ Moving Average & EWMA smoothing

✔️ AutoRegressive (AR) model

✔️ ARIMA & SARIMA forecasting

✔️ Train/Test forecasting approach

✔️ Model evaluation stored automatically in CSV

✔️ Clean folder structure & configs

✔️ Logging support

✔️ CLI commands to run steps individually

🗂️ Project Structure
project/
│
├── data/
│   └── airline-passengers.csv
│
├── outputs/
│   ├── stats.png
│   ├── MA_EWMA.png
│   ├── arima_vs_sarima.png
│   ├── metrics.csv
│   └── app.log
│
├── scripts/
│   ├── time_series.py
│   ├── model_metrics.py
│   └── (optional utils)
│
├── config.json
├── requirements.txt
├── README.md
└── .gitignore

⚙️ Setup Instructions
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Place dataset

Put airline-passengers.csv into data/ directory.

📦 Configuration (config.json)

All model parameters & paths are externalized:

{
    "data_path": "data/airline-passengers.csv",
    "output_path": "outputs/",
    "arima_order": [1,1,1],
    "sarima_order": [1,1,1,12],
    "train_test_split": 12
}


You can tune:

ARIMA p/d/q

SARIMA seasonal params

Forecast window

File locations

📊 Running the Pipeline
▶️ Run everything
python -m scripts.time_series --mode all

🧪 Only ADF test
python -m scripts.time_series --mode adf

📈 Decomposition and summary CSV
python -m scripts.time_series --mode stats

🔄 Smoothing
python -m scripts.time_series --mode smooth

🔁 AutoReg model
python -m scripts.time_series --mode ar

🤖 Train ARIMA & SARIMA model
python -m scripts.time_series --mode models

📉 Only generate metrics
python -m scripts.time_series --mode metrics

🧠 Model Evaluation

Metrics written automatically into:

outputs/metrics.csv


Evaluated using:

MAE — Mean Absolute Error

RMSE — Root Mean Square Error

MAPE (%) — Mean Absolute Percentage Error

R² Score — Coefficient of Determination

Example:

Model	MAE	RMSE	MAPE (%)	R2 Score
ARIMA	66.24	91.22	12.46	-0.50
SARIMA	18.31	22.54	3.87	0.92

SARIMA typically outperforms ARIMA because it captures seasonal patterns.

📥 Output Examples

All visual and numeric artifacts are exported to /outputs/:

stats.png → additive/multiplicative decomposition

MA_EWMA.png → smoothing comparison

arima_vs_sarima.png → forecast comparison

metrics.csv → model evaluation

app.log → pipeline logs

🧩 Code Highlights

⛓️ Modularity → models, metrics, stats separated

📁 Config file → no hardcoded parameters

🧭 Logging → traceable pipeline

🛡️ Exception handling → avoids crashes

📊 CSV metrics → reproducibility

🧠 Future Improvements

🔮 Add Auto ARIMA

pmdarima.auto_arima()


🔮 Add Prophet forecasting
Great for strong yearly seasonality.

🔮 Deploy via Streamlit or Dash
Interactive dashboards for business users.

🔮 Deep Learning (LSTM / GRU)
Sequence-based forecasting using PyTorch or TensorFlow.

📜 Dataset Info

The classic Airline Passengers Time Series Dataset
Contains:

monthly passenger counts

strong trend

strong seasonality (12 months)

Perfect for time-series learning.

🧑‍💻 Author

Developed as part of hands-on Python AI/ML time-series learning.
Feel free to fork, extend, or PR improvements!

🏁 Final Notes

This repository is designed to be:

Beginner-friendly

Interview-ready

Notebook-free

Modular and clean

You can easily plug in:

prophet

Holt-Winters

XGBoost forecasting

LSTM / Transformer models