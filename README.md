# 📈 Stock Price Prediction (LSTM)

Time-series forecasting of Apple (AAPL) daily closing price using a stacked LSTM network, with a secondary SVR model built for comparison.

> 🌱 One of my early practice projects — built while first learning time-series forecasting with LSTMs, using the classic "close-price + lookback window" approach. Kept here to show where the journey started. My primary ML projects are linked at the bottom.

---

## 🔍 Approach

- **Data:** ~1,258 days of AAPL daily OHLCV data (2015–2020)
- **Preprocessing:** Used only the `close` price, scaled with `MinMaxScaler` (0–1), split 65/35 train-test
- **Windowing:** 100-day lookback window — each input sequence is the previous 100 days, predicting the next day's close
- **Model:** Stacked LSTM (`50 → 50 → 50` units) + Dense output layer, trained for 100 epochs
- **Comparison model:** An SVR (RBF kernel) on a 10-day window, included to compare a non-deep-learning baseline
- **Extension:** Recursive 30-day forward forecast, feeding each prediction back in as input for the next step

## 🧠 How an LSTM works (quick primer)

An LSTM is a type of recurrent neural network built to handle sequences — like 100 days of stock prices — by carrying a **cell state** forward through time as a kind of running memory. At each time step, three gates decide what happens to that memory:

- **Forget gate** — decides what old information to drop
- **Input gate** — decides what new information to add
- **Output gate** — decides what to output at this step, based on the updated memory

Stacking 3 LSTM layers (as this model does) lets later layers learn longer-range, higher-level patterns from the sequence the earlier layers already processed.

<p align="center">
  <img src="images/lstm_diagram.svg" width="700" alt="Conceptual diagram of stacked LSTM processing a price sequence">
</p>

## 📊 Results

| Metric | Train | Test |
|---|---|---|
| RMSE | 141.7 | 237.7 |

**Honest takeaway:** Test RMSE is meaningfully higher than train RMSE. This is a well-documented limitation of this exact approach — an LSTM trained only on lagged close prices tends to learn a "shifted echo" of the last known price rather than genuine predictive signal, so it tracks direction well short-term but lags on sharp moves (visible in the chart below, especially around the March 2020 volatility). Including this here deliberately, since recognizing *why* a model underperforms is as important as the metric itself.

<p align="center">
  <img src="images/actual_vs_predicted.png" width="600" alt="Actual vs train/test predicted close price">
</p>

<p align="center">
  <img src="images/forecast_extension.png" width="600" alt="30-day recursive forecast extension">
</p>

## ⚙️ Tech Stack

`Python` · `TensorFlow / Keras` · `scikit-learn` · `pandas` · `NumPy` · `matplotlib`

## 📁 What's in this repo

- `Stock_Price_Prediction.ipynb` — full notebook: data loading → preprocessing → LSTM model → evaluation → forecast → SVR comparison
- `AAPL.csv` — historical daily OHLCV data for AAPL (2015–2020)

## 🔗 Dataset

The data follows the [Tiingo](https://www.tiingo.com/) API schema (`close`, `adjClose`, `adjHigh`, etc.). Equivalent historical AAPL price data can be pulled from:
- [Yahoo Finance — AAPL Historical Data](https://finance.yahoo.com/quote/AAPL/history)
- [Tiingo API](https://api.tiingo.com/) (free tier available, used for the original pull in this project)

## 🔗 More of my work

- **[Pharmaceutical Inventory Demand Forecasting](https://github.com/hamzaikram2026/Pharmaceutical-Inventory-Demand-Forecasting-using-Machine-Learning)** — RandomForestRegressor, R² = 0.95
- **[AutoInsight-Automated EDA Predictive Modeling Pipeline](https://github.com/hamzaikram2026/AutoInsight-Automated_EDA-Predictive_Modeling_Pipeline-)** — automated EDA + ML pipeline, deployed on Streamlit

---
*Hamza Ikram — [GitHub](https://github.com/hamzaikram2026)*


