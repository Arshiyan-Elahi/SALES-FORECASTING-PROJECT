from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from tensorflow.keras.models import load_model


st.set_page_config(page_title="Sales Forecasting (LSTM)", page_icon="📈", layout="wide")

REPO_DIR = Path(__file__).resolve().parent

DATA_PATH = REPO_DIR / "airline-passengers.csv"
MODEL_PATH = REPO_DIR / "model.keras"
SCALER_PATH = REPO_DIR / "scaler.pkl"
METRICS_PATH = REPO_DIR / "metrics.json"

TIME_STEP = 12


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    """Load history for plotting (no ML training happens here)."""
    if not DATA_PATH.exists():
        st.error(f"Missing dataset file: {DATA_PATH.name}")
        return pd.DataFrame()

    df = pd.read_csv(DATA_PATH)
    df["Month"] = pd.to_datetime(df["Month"])
    df.set_index("Month", inplace=True)
    if "Passengers" not in df.columns:
        st.error("Dataset does not contain a `Passengers` column.")
        return pd.DataFrame()
    return df[["Passengers"]].sort_index()


@st.cache_resource(show_spinner=True)
def load_artifacts() -> tuple[object | None, object | None, dict]:
    """
    Load the pre-trained model + fitted scaler + saved metrics.

    IMPORTANT: Streamlit Cloud must not retrain the model on every app load.
    """
    errors: list[str] = []
    metrics: dict = {}

    if not MODEL_PATH.exists():
        errors.append(f"Missing `{MODEL_PATH.name}`. Run `train_model.py` once locally.")
    if not SCALER_PATH.exists():
        errors.append(f"Missing `{SCALER_PATH.name}`. Run `train_model.py` once locally.")
    if not METRICS_PATH.exists():
        errors.append(f"Missing `{METRICS_PATH.name}`. Run `train_model.py` once locally.")

    if errors:
        # We return None values and show a helpful message in the UI.
        return None, None, {"errors": errors}

    model = load_model(MODEL_PATH, compile=False)
    scaler = joblib.load(SCALER_PATH)

    try:
        with METRICS_PATH.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
    except Exception as e:
        metrics = {"errors": [f"Could not read metrics.json: {e}"]}

    return model, scaler, metrics


def recursive_forecast(model, scaler, history_scaled: np.ndarray, months_ahead: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Forecast recursively:
    - take the last 12 scaled values
    - predict the next scaled value
    - append it to the window
    - repeat
    """
    window = history_scaled[-TIME_STEP:].astype(np.float32)  # shape: (12, 1)
    predictions_scaled: list[float] = []

    for _ in range(months_ahead):
        x_input = window.reshape(1, TIME_STEP, 1)  # shape: (1, 12, 1)
        next_scaled = model.predict(x_input, verbose=0)
        next_scaled_value = float(next_scaled[0, 0])
        predictions_scaled.append(next_scaled_value)

        # Slide the window forward by 1 step.
        window = np.vstack([window[1:], [[next_scaled_value]]])

    predictions_scaled_arr = np.array(predictions_scaled, dtype=np.float32).reshape(-1, 1)
    predictions_real = scaler.inverse_transform(predictions_scaled_arr).reshape(-1)

    return predictions_real, predictions_scaled_arr


def main() -> None:
    st.title("Sales Forecasting (Monthly) using LSTM")
    st.markdown(
        """
This app predicts future monthly passengers/sales using a pre-trained **LSTM** model.

To keep it lightweight, the model is **trained once** using `train_model.py`, and this Streamlit app only **loads**:
- `model.keras`
- `scaler.pkl`
- `metrics.json`
"""
    )

    history_df = load_history()
    model, scaler, metrics = load_artifacts()

    if isinstance(metrics, dict) and "errors" in metrics:
        st.error("Model artifacts are missing or unreadable.")
        for msg in metrics["errors"]:
            st.write(f"- {msg}")
        st.stop()

    if history_df.empty:
        st.error("No history data to plot.")
        st.stop()

    # Model evaluation (saved during training).
    rmse = metrics.get("rmse")
    if rmse is not None:
        st.metric(label="Test RMSE (precomputed)", value=f"{rmse:.4f}")

    st.subheader("Historical Passenger Data")
    fig_history = go.Figure()
    fig_history.add_trace(
        go.Scatter(x=history_df.index, y=history_df["Passengers"], mode="lines", name="History")
    )
    fig_history.update_layout(
        xaxis_title="Month",
        yaxis_title="Passengers",
        legend_title="Series",
        margin=dict(l=0, r=0, t=30, b=0),
    )
    st.plotly_chart(fig_history, use_container_width=True)

    st.divider()

    st.subheader("Forecast")
    months_ahead = st.slider("How many future months to predict?", min_value=1, max_value=24, value=12)

    if st.button("Generate Forecast", type="primary", use_container_width=True):
        with st.spinner("Generating forecast..."):
            # Scale history using the already-fitted scaler (no retraining).
            history_scaled = scaler.transform(history_df)  # shape: (n_samples, 1)

            forecast_real, _forecast_scaled = recursive_forecast(
                model=model,
                scaler=scaler,
                history_scaled=history_scaled,
                months_ahead=months_ahead,
            )

            last_date = history_df.index[-1]
            future_index = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=months_ahead,
                freq="MS",  # month start
            )

            forecast_df = pd.DataFrame(
                {"Month": future_index, "Forecasted_Passengers": forecast_real}
            )
            forecast_df["Forecasted_Passengers"] = forecast_df["Forecasted_Passengers"].round(2)

            # Plot: history + forecast with different colors.
            fig_forecast = go.Figure()
            fig_forecast.add_trace(
                go.Scatter(
                    x=history_df.index,
                    y=history_df["Passengers"],
                    mode="lines",
                    name="History",
                    line=dict(color="royalblue"),
                )
            )
            fig_forecast.add_trace(
                go.Scatter(
                    x=future_index,
                    y=forecast_real,
                    mode="lines+markers",
                    name="Forecast",
                    line=dict(color="orange"),
                )
            )
            fig_forecast.update_layout(
                xaxis_title="Month",
                yaxis_title="Passengers",
                legend_title="Series",
                margin=dict(l=0, r=0, t=30, b=0),
            )

            st.plotly_chart(fig_forecast, use_container_width=True)

            st.subheader("Forecast Table")
            st.dataframe(
                forecast_df.style.format({"Forecasted_Passengers": "{:.2f}"}),
                use_container_width=True,
                height=420,
            )

            st.caption("Forecast is recursive: each future step uses the previous prediction as input.")


if __name__ == "__main__":
    main()

