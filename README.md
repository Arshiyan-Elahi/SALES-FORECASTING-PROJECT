
# Sales Forecasting using LSTM (Time Series Analysis)

## Overview

This project focuses on forecasting future sales using a Long Short-Term Memory (LSTM) neural network. The objective is to analyze historical time-series data and predict future demand patterns to support inventory planning and business decision-making.

Time-series forecasting is essential for reducing stockouts, optimizing inventory, and understanding seasonal demand fluctuations.

---

## Dataset

The dataset contains monthly passenger data (used as a proxy for sales trend modeling). It includes:

* Date (Month-Year)
* Monthly passenger counts (sales equivalent)

The dataset exhibits:

* Upward growth trend
* Strong seasonal patterns
* Cyclical fluctuations

---

## Project Workflow

### 1. Data Preprocessing

* Converted date column to datetime format
* Set time index
* Scaled values using MinMaxScaler

### 2. Exploratory Data Analysis (EDA)

Visualizations performed:

* Trend analysis
* Rolling mean smoothing
* Seasonal monthly averages
* Train-test chronological split

### 3. Sequence Creation

* Created sequences using previous 12 months
* Used sliding window approach for time-series modeling

### 4. Model Architecture

* LSTM layer with 50 units
* Dense output layer
* Optimizer: Adam
* Loss function: Mean Squared Error

### 5. Model Evaluation

* Evaluated using RMSE (Root Mean Squared Error)
* Compared Actual vs Predicted values
* Visualized forecast trends

---

## Key Insights

* Clear seasonal demand peaks observed annually
* Long-term growth trend detected
* LSTM successfully captured sequential dependencies

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-learn
* TensorFlow / Keras

---

## Results

* Model achieved stable RMSE
* Forecast aligned closely with actual trend
* Future 12-month forecast generated

---

## Business Impact

This model can help businesses:

* Predict monthly sales demand
* Optimize inventory planning
* Reduce supply chain inefficiencies
* Improve decision-making based on seasonal trends

---

## Author

Arshiyan Elahi
Computer Engineering | AI & Data Science

