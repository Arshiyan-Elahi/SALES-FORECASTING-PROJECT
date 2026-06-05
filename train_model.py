"""
Train the LSTM forecasting model ONCE and save artifacts for Streamlit.

This matches the logic used in `SALES_FORECASTING_PROJECT.ipynb`:
- Load airline-passengers dataset
- Convert `Month` to datetime and set as index
- Scale with MinMaxScaler
- Create sliding windows of the previous 12 months
- Train an LSTM(50) + Dense(1) model
- Compute RMSE on the test set (after inverse-transform back to real values)
- Save:
  - model.keras
  - scaler.pkl
  - metrics.json
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.models import Sequential


REPO_DIR = Path(__file__).resolve().parent

DATA_PATH = REPO_DIR / "airline-passengers.csv"
MODEL_PATH = REPO_DIR / "model.keras"
SCALER_PATH = REPO_DIR / "scaler.pkl"
METRICS_PATH = REPO_DIR / "metrics.json"

TIME_STEP = 12
EPOCHS = 20
BATCH_SIZE = 16


def create_sequences(data: np.ndarray, time_step: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Create sliding-window sequences exactly like the notebook."""
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i : (i + time_step)])
        y.append(data[i + time_step])
    return np.array(X), np.array(y)


def load_dataset(path: Path) -> pd.DataFrame:
    """Load dataset and prepare the datetime index (matches notebook)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Make sure `airline-passengers.csv` exists in the repo root."
        )

    df = pd.read_csv(path)
    df["Month"] = pd.to_datetime(df["Month"])
    df.set_index("Month", inplace=True)

    # The notebook ends up scaling only the passenger series (single column after indexing).
    if "Passengers" not in df.columns:
        raise ValueError(f"Expected a 'Passengers' column, but got: {list(df.columns)}")

    return df[["Passengers"]].sort_index()


def build_model(time_step: int) -> Sequential:
    """Build an LSTM model exactly like the notebook."""
    model = Sequential()
    model.add(LSTM(50, return_sequences=False, input_shape=(time_step, 1)))
    model.add(Dense(1))
    model.compile(optimizer="adam", loss="mse")
    return model


def main() -> None:
    df = load_dataset(DATA_PATH)

    # Notebook logic: fit scaler on the entire dataframe (only the Passengers column).
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(df)  # shape: (n_samples, 1)

    X, y = create_sequences(scaled_data, time_step=TIME_STEP)
    X = X.reshape(X.shape[0], X.shape[1], 1)

    # Notebook logic: chronological split using 80% of sequences for training.
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = build_model(TIME_STEP)
    model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE)

    pred = model.predict(X_test, verbose=0)

    # Notebook logic: inverse-transform predictions and targets back to real values.
    pred_rescaled = scaler.inverse_transform(pred)
    y_test_rescaled = scaler.inverse_transform(y_test)

    rmse = float(np.sqrt(mean_squared_error(y_test_rescaled, pred_rescaled)))

    # Save artifacts for the Streamlit app.
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump({"rmse": rmse}, f, indent=2)

    print(f"RMSE (test set): {rmse:.4f}")
    print(f"Saved model:   {MODEL_PATH.name}")
    print(f"Saved scaler:  {SCALER_PATH.name}")
    print(f"Saved metrics: {METRICS_PATH.name}")


if __name__ == "__main__":
    main()

