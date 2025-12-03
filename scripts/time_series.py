import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from scripts.model_metrics import evaluate_and_store


df = pd.read_csv(r'data\\airline-passengers.csv', parse_dates=['Month'], index_col='Month')


def augdfullertest(df):
    """
    Perform Augmented Dickey-Fuller (ADF) stationarity test using seasonal differencing.

    Steps:
    1. Create a new column 'diff1' that applies a 12-month differencing to airline passengers.
       This handles seasonal variation directly.
    2. Plot the differenced series.
    3. Run adfuller on the differenced data and print p-value.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing a 'Passengers' column indexed by Month.

    Returns
    -------
    None
    Prints ADF p-value to console.
    """
    df['diff1'] = df['Passengers'].diff(12)
    df['diff1'].plot()
    result = adfuller(df['diff1'].dropna())
    print("p-value:", result[1])


def stats(df):
    """
    Perform additive and multiplicative time series decomposition.

    Decomposition shows:
    - trend
    - seasonal component
    - residual noise

    This function produces two decomposition plots and saves them to disk.

    Parameters
    ----------
    df : pandas.DataFrame
        Input time series dataset.

    Returns
    -------
    None
    Saves PNG image to .\\outputs\\stats.png
    """
    seasonal_add = seasonal_decompose(df['Passengers'], model='additive', period=12)
    seasonal_add.plot()

    seasonal_mul = seasonal_decompose(df['Passengers'], model='multiplicative', period=12)
    seasonal_mul.plot()

    plt.savefig('.\\outputs\\stats.png')
    plt.close()


def smooth(df):
    """
    Apply smoothing techniques to the time series:

    1. 12-month moving average (MA_12)
    2. Exponential weighted moving average (EWMA_0.1)

    This visually reduces noise and highlights trend.

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    None
    Saves plot to .\\outputs\\MA_EWMA.png
    """
    df['MA_12'] = df['Passengers'].rolling(window=12).mean()
    df['EWMA_0.1'] = df['Passengers'].ewm(alpha=0.1).mean()

    plt.figure(figsize=(12,5))
    plt.plot(df['Passengers'], label='Original', alpha=0.5)
    plt.plot(df['MA_12'], label='MA 12', color='red')
    plt.plot(df['EWMA_0.1'], label='EWMA 0.1', color='green')
    plt.legend()
    plt.savefig('.\\outputs\\MA_EWMA.png')
    plt.close()


def ARmodel(df):
    """
    Train AutoRegressive (AR) model using seasonal differencing.

    Uses AR(1) and AR(2):
    - Prints model summary for AR(1)
    - Compares AIC/BIC for AR(2)

    Parameters
    ----------
    df : pandas.DataFrame

    Returns
    -------
    None
    Outputs printed to console.
    """
    series = df['diff1'].dropna()

    model = AutoReg(series, lags=1)
    result = model.fit()
    print(result.summary())

    model2 = AutoReg(series, lags=2)
    result2 = model2.fit()
    print(result2.aic, result2.bic)


def arima_vs_sarima(df):
    """
    Train ARIMA and SARIMA models, compare them visually and return forecast outputs.

    Pipeline:
    1. Split dataset into training (all except last 12 months) and test (last 12 months).
    2. Fit ARIMA(1,1,1)
    3. Fit SARIMA(1,1,1)(1,1,1,12)
    4. Generate in-sample predictions on test index.
    5. Plot Train, Test, ARIMA Forecast, SARIMA Forecast.

    Parameters
    ----------
    df : pandas.DataFrame
        Expected to contain a 'Passengers' column indexed by datetime.

    Returns
    -------
    test : pandas.Series
        Ground truth of last 12 months.
    arima_forecast : pandas.Series
        ARIMA predictions aligned to test index.
    sarima_forecast : pandas.Series
        SARIMA predictions aligned to test index.
    """
    passenger = df['Passengers']

    train = passenger.iloc[:-12]
    test = passenger.iloc[-12:]

    # ARIMA baseline
    arima_model = ARIMA(train, order=(1,1,1))
    arima_result = arima_model.fit()
    arima_forecast = arima_result.predict(start=test.index[0], end=test.index[-1])

    # Seasonal ARIMA
    sarima_model = SARIMAX(train, order=(1,1,1), seasonal_order=(1,1,1,12))
    sarima_result = sarima_model.fit()
    sarima_forecast = sarima_result.predict(start=test.index[0], end=test.index[-1])

    # Visualization
    plt.figure(figsize=(10,8))
    plt.subplot(2,1,1)
    plt.plot(train, label='Train')
    plt.plot(test, label='Test')
    plt.plot(arima_forecast, label='ARIMA Forecast', color='red')
    plt.title("ARIMA Model")
    plt.legend()

    plt.subplot(2,1,2)
    plt.plot(train, label='Train')
    plt.plot(test, label='Test')
    plt.plot(sarima_forecast, label='SARIMA Forecast', color='green')
    plt.title("SARIMA Model")
    plt.legend()

    plt.tight_layout()
    plt.savefig('.\\outputs\\arima_vs_sarima.png')
    plt.close()

    return test, arima_forecast, sarima_forecast


if __name__ == '__main__':
    augdfullertest(df)
    stats(df)
    smooth(df)
    ARmodel(df)

    # Generate predictions
    test, f_arima, f_sarima = arima_vs_sarima(df)

    # Store evaluation metrics
    evaluate_and_store("ARIMA", test, f_arima, csv_path=".\\outputs\\metrics.csv")
    evaluate_and_store("SARIMA", test, f_sarima, csv_path=".\\outputs\\metrics.csv")
