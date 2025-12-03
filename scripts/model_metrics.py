import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import os


def evaluate_and_store(
        model_name: str,
        actual,
        forecast,
        csv_path: str = "model_metrics.csv",
        round_digits: int = 4
    ):
    """
    Evaluate forecasting model performance and append metrics to a CSV file.

    Parameters
    ----------
    model_name : str
        Name or label of the model (e.g., "ARIMA", "SARIMA", "Prophet").
    
    actual : pd.Series or array-like
        Ground truth time-series values (test set).
    
    forecast : pd.Series or array-like
        Predicted values aligned to `actual` index.
    
    csv_path : str, optional (default="model_metrics.csv")
        Path where the metrics CSV will be written or appended.
    
    round_digits : int, optional
        Number of decimal places to round metric values.

    Metrics Stored
    --------------
    - MAE (Mean Absolute Error)
    - RMSE (Root Mean Squared Error)
    - MAPE (%) (Mean Absolute Percentage Error)
    - R2 Score (Coefficient of Determination)

    Behavior
    --------
    - Creates CSV if not exists
    - Appends new row if exists
    - Handles pandas/numpy input types
    - Rounds metrics for easier readability

    Returns
    -------
    metrics_dict : dict
        Dictionary of computed metric values.
    
    Side Effects
    ------------
    Writes or appends a CSV file to disk at `csv_path`.
    
    Raises
    ------
    ValueError
        If arrays are misaligned or contain NaN values.
    """
    
    # Convert inputs to Series for alignment
    actual = pd.Series(actual)
    forecast = pd.Series(forecast)

    # Safety check — actual & forecast must match in size
    if len(actual) != len(forecast):
        raise ValueError(
            f"[ERROR] Metrics input mismatch: actual={len(actual)} forecast={len(forecast)}"
        )

    # Handle division by zero in MAPE
    if (actual == 0).any():
        raise ValueError("[ERROR] MAPE cannot be computed — actual contains zero values.")

    # Compute metrics
    mae = mean_absolute_error(actual, forecast)
    rmse = np.sqrt(mean_squared_error(actual, forecast))
    mape = np.mean(np.abs((actual - forecast) / actual)) * 100
    r2 = r2_score(actual, forecast)

    # Round values (clean output)
    metrics_dict = {
        "model": model_name,
        "MAE": round(mae, round_digits),
        "RMSE": round(rmse, round_digits),
        "MAPE (%)": round(mape, round_digits),
        "R2 Score": round(r2, round_digits),
    }

    # Append or create CSV
    if os.path.exists(csv_path):
        existing = pd.read_csv(csv_path)
        updated = pd.concat([existing, pd.DataFrame([metrics_dict])], ignore_index=True)
    else:
        updated = pd.DataFrame([metrics_dict])

    updated.to_csv(csv_path, index=False)
    print(f"Metrics saved for {model_name}")

    return metrics_dict
