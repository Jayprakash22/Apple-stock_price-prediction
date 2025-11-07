# Apple Stock Price Forecasting

**Forecasting Apple (AAPL) stock prices** using a hybrid approach: classical time-series models (SARIMAX/ARIMA) and deep learning (LSTM / Conv1D). The notebook demonstrates data cleaning, exploratory analysis, feature engineering, model training, residual modelling (SARIMAX residuals used to train LSTM), evaluation, visualization, and model persistence.

---

## Table of contents
- [Project goal](#project-goal)  
- [What’s included](#whats-included)  
- [Key components & approach](#key-components--approach)  
- [Dataset](#dataset)  
- [Dependencies](#dependencies)  
- [How to run](#how-to-run)  
- [Notebook structure](#notebook-structure)  
- [Results and visualization](#results-and-visualization)  
- [Future work](#future-work)  
- [License](#license)

---

## Project goal
Build and compare different approaches for forecasting Apple stock prices:
- Classical time-series forecasting using SARIMAX/ARIMA.
- Sequence modelling using LSTM and Conv1D.
- Hybrid approach: model residuals from SARIMAX with LSTM for improved short-term forecasts.
- Provide reproducible preprocessing, visualization, training, evaluation and saved models.

---

## What’s included
- Jupyter Notebook: `Apple_stock (1) copy 2.ipynb` — complete pipeline and experiments.
- Model saving/loading snippets (joblib for SARIMAX, `.h5` for Keras LSTM).
- Visual analysis: trend, seasonality, residuals, and prediction plots.
- Examples of feature engineering (log returns, rolling stats, lag features) and scaling (MinMaxScaler).
- Evaluation using regression metrics (MSE / RMSE / MAE).

---

## Key components & approach
1. **Data loading & preprocessing**
   - Parse `Date` column to datetime, set time index, filter business hours/days where appropriate.
   - Compute log returns, lag features, rolling means, and handle missing values.
   - Add/optionally use external features (examples present in the notebook: `nasdaq_index`, `sp500_index`, `inflation_rate`, `unemployment_rate`, `interest_rate`, `market_sentiment`) for exogenous modelling.

2. **Exploratory data analysis (EDA)**
   - Plot closing prices, moving averages, seasonality/trend decomposition, residuals.

3. **Classical time-series**
   - Fit an ARIMA / SARIMAX model on returns or log-returns.
   - Evaluate in-sample/out-of-sample predictions and residual diagnostics.

4. **Deep learning**
   - Prepare supervised sequences (time steps, lookback windows).
   - Build and train LSTM (and optional Conv1D + LSTM) architectures.
   - Use MinMax scaling for inputs/targets.
   - Save and reload Keras LSTM model (`.h5`) and scalers (`joblib`).

5. **Hybrid modelling**
   - Use SARIMAX predictions to compute residuals, then train an LSTM on residuals to model the leftover signal and add back to SARIMAX forecasts.

6. **Evaluation & visualization**
   - Plot predicted vs actual prices for test windows.
   - Compute RMSE / MAE / MSE.
   - Save model artifacts for future inference.

---

## Dataset
- The notebook expects a preloaded CSV-style dataset (historical Apple stock data).
- Typical columns used: `Date`, `Open`, `High`, `Low`, `Close`, `Adj Close` / `stock_price`, `Volume`.
- Notebook also references exogenous features such as `nasdaq_index`, `sp500_index`, `inflation_rate`, `unemployment_rate`, `interest_rate`, `market_sentiment` (these are optional and demonstrated as example features in the notebook).
- There are cells to save/load a `preloaded_data.csv` which the later cells reference.

> If you don't have the auxiliary features, the notebook still runs with only the core stock price columns — just comment out or remove the exogenous parts.

---

## Dependencies
Create a virtual environment and install packages similar to:

```bash
pip install -r requirements.txt
```

Example `requirements.txt` (not exhaustive; adjust versions if needed):
```
pandas
numpy
matplotlib
seaborn
scikit-learn
statsmodels
tensorflow
keras
joblib
nbformat
jupyter
```

---

## How to run
1. Clone the repository and open the notebook in JupyterLab/Notebook.
2. Ensure the dataset (CSV) is present in the working directory. If pre-saved models are referenced (e.g., `sarimax_model.pkl`, `lstm_model.h5`), either place them into the repo or re-run the training cells to regenerate them.
3. Execute cells in order. Key cells:
   - Data loading & preprocessing
   - EDA and visualizations
   - SARIMAX/ARIMA training and diagnostics
   - LSTM training (sequence preparation, model build, training)
   - Hybrid residual modelling
   - Model saving & inference

---

## Notebook structure (high level)
- **Imports & helper functions**: all library imports and small utilities.
- **Data loading & cleaning**: CSV load, set datetime index, handle missing values.
- **Feature engineering**: returns, lags, rolling means, exogenous variables.
- **EDA & plotting**: price plots, decomposition, ACF/PACF checks.
- **SARIMAX/ARIMA**: fit, predict, save with `joblib`.
- **Deep Learning (LSTM/Conv1D)**: prepare sequences, build model, train, save model.
- **Hybrid**: compute residuals from SARIMAX, train LSTM on residuals, combine predictions.
- **Results & evaluation**: plotting predictions vs actual, compute RMSE/MAE.

---

## Results & notes
- The notebook contains visualization and evaluation cells. Exact numeric metrics depend on training settings (lookback window, network architecture, hyperparameters) and the dataset time range.
- The hybrid approach (SARIMAX + LSTM on residuals) is implemented as an experiment in the notebook — this often helps capture both deterministic/exogenous structure (SARIMAX) and nonlinear residual patterns (LSTM).

---

## Future work / improvements
- Hyperparameter tuning (GridSearch / Bayesian optimization) for SARIMAX and LSTM.
- Expand feature set (technical indicators, sentiment signals from news/tweets).
- Experiment with additional sequence models (Transformer-based models for time series).
- Backtesting trading strategy using the predictions (paper-trading simulation).
- Add unit tests and CI, and package model inference code as a script / REST API.

---

## License
Include your preferred license (e.g., MIT). Example:

```
MIT License
```

---

## Contact
Project by: *Jay Prakash*

