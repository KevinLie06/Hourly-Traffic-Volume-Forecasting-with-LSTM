# Hourly Traffic Volume Forecasting with LSTM

Deep learning project that forecasts hourly traffic volume on the Interstate 94 (I-94) highway using a Long Short-Term Memory (LSTM) network built with TensorFlow/Keras.

> **Note:** Items marked `TODO` must be filled in with your own results after running the notebook.

## Table of Contents

1. [Introduction](#1-introduction)
2. [Case Description](#2-case-description)
3. [Data Description](#3-data-description)
4. [Performance Analysis](#4-performance-analysis)
5. [Coding](#5-coding)
6. [Repository Structure and How to Run](#6-repository-structure-and-how-to-run)
7. [References](#7-references)

---

## 1. Introduction

Traffic congestion affects travel time, fuel consumption, and safety. Accurate short-term forecasts of traffic volume help traffic agencies plan lane management and signal control, and help commuters choose better departure times.

Traffic volume is a **time series**: the number of vehicles in the next hour depends strongly on the previous hours (rush-hour patterns), on the day of the week and season, and on external factors such as weather and holidays. Recurrent Neural Networks (RNNs) are designed for this kind of sequential data. This project uses an **LSTM**, an RNN variant with gating mechanisms that can retain information over longer sequences and mitigate the vanishing-gradient problem of plain RNNs.

**Objectives**

- Build an end-to-end LSTM pipeline: cleaning, feature engineering, sequence construction, training, and evaluation.
- Forecast the traffic volume of the next hour from the previous 24 hours of observations.
- Compare the LSTM with a simple naive baseline to verify that the model adds real value.

---

## 2. Case Description

| Item | Description |
|---|---|
| **Problem type** | Supervised time-series regression (one-step-ahead forecasting) |
| **Task** | Predict `traffic_volume` at hour *t* using the previous 24 hours (*t-24 ... t-1*) |
| **Input** | Sequence of shape `(24, n_features)`: weather, holiday flag, calendar features, and past traffic volume |
| **Output** | One value: traffic volume (vehicles per hour) at hour *t* |
| **Model** | Stacked LSTM (64 → 32 units) with dropout and dense output |
| **Metrics** | MAE, RMSE, R² (on original scale, after inverse transform) |
| **Baseline** | Naive forecast: traffic of the previous hour |

**Methodological decisions**

- **Chronological split (70% / 15% / 15%)** instead of a random split, so the model is never trained on the future.
- **Scalers are fitted on the training set only** to avoid data leakage.
- **Cyclical encoding** (sin/cos) for hour and month, so that hour 23 and hour 0 are treated as neighbors.
- **One-hot encoding** for weather category, because a label encoding would imply a false ordering.

---

## 3. Data Description

**Source:** [Metro Interstate Traffic Volume (Kaggle)](https://www.kaggle.com/datasets/anshtanwar/metro-interstate-traffic-volume). Hourly westbound I-94 traffic measured by a Minnesota DoT station between Minneapolis and St. Paul, combined with hourly weather and holiday information. The data covers roughly October 2012 to September 2018 (about 48,000 raw rows).

### Features

| Column | Type | Description |
|---|---|---|
| `holiday` | categorical | Name of a US national or regional holiday, or `None` |
| `temp` | numeric | Average temperature in Kelvin |
| `rain_1h` | numeric | Rain in the hour (mm) |
| `snow_1h` | numeric | Snow in the hour (mm) |
| `clouds_all` | numeric | Cloud cover (%) |
| `weather_main` | categorical | Short weather group (Clear, Clouds, Rain, Snow, etc.) |
| `weather_description` | categorical | Detailed weather description (not used in the model) |
| `date_time` | datetime | Hour of the measurement |
| `traffic_volume` | numeric | **Target**: hourly traffic volume (vehicles) |

### Preprocessing

| Step | Reason |
|---|---|
| Sort by `date_time`, drop rows with duplicate timestamps | The raw data contains several weather records for the same hour |
| Set `temp` values below 200 K to NaN | 0 K is a physically invalid sensor value |
| Clip `rain_1h` at the 99.9th percentile | Extreme outlier (thousands of mm in one hour) |
| Resample to a strict hourly frequency (`asfreq('h')`) | LSTM windows require evenly spaced steps |
| Interpolate gaps of up to 6 hours, drop the rest | Fill short gaps without inventing long periods of data |
| Convert `holiday` to a binary flag | Name of the holiday is not needed |
| Add `hour`, `day_of_week`, `month`, `is_weekend` | Capture daily and weekly seasonality |
| Add sin/cos encoding of hour and month | Preserve cyclical nature of time |
| One-hot encode `weather_main` | Avoid false ordinal relationships |
| MinMax scaling (fitted on training data only) | Stable LSTM training |

### Dataset statistics

| Item | Value |
|---|---|
| Rows after cleaning | `TODO` (from `len(df)`) |
| Train / validation / test samples | `TODO` (from `X_train.shape`, `X_val.shape`, `X_test.shape`) |
| Number of input features | `TODO` (from `X_train.shape[2]`) |
| Mean / max traffic volume | `TODO` (from `df['traffic_volume'].describe()`) |

### Exploratory observations

Add the figures from the EDA blocks to `images/` and describe what you see, for example:

- Distribution of `traffic_volume`: `TODO` (e.g. bimodal with a peak near zero and a peak at high volume)
- Volume by hour: `TODO` (e.g. morning and evening rush-hour peaks on weekdays)
- Weekday vs weekend: `TODO`

![Distribution](images/distribution.png)
![Hourly pattern](images/hourly_boxplot.png)
![Weekday vs weekend](images/weekday_weekend.png)


---

## 4. Performance Analysis

### 4.1 Model configuration

| Hyperparameter | Value |
|---|---|
| Window length | 24 hours |
| Architecture | LSTM(64, return sequences) → Dropout(0.2) → LSTM(32) → Dropout(0.2) → Dense(16, ReLU) → Dense(1) |
| Optimizer / loss | Adam / MSE |
| Batch size | 64 |
| Max epochs | 50 with EarlyStopping (patience 5, restore best weights) |
| Epochs actually run | `TODO` |

### 4.2 Test-set results

Fill in the output of Block 14 (metrics are computed on the original scale, vehicles per hour).

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Naive baseline (previous hour) | `TODO` | `TODO` | `TODO` |
| **LSTM** | `TODO` | `TODO` | `TODO` |

### 4.3 Training curves

![Loss curve](images/loss_curve.png)


Discuss: Did the validation loss follow the training loss? A growing gap suggests overfitting; both curves staying high suggests underfitting. `TODO`

### 4.4 Predictions vs. actual

![Prediction vs actual](images/prediction_vs_actual.png)


Discuss: Does the model capture rush-hour peaks and weekday/weekend differences? Where does it lag or miss? `TODO`

### 4.5 Error analysis (optional but recommended)

Use the code in [Section 5.4](#54-optional-error-analysis-by-hour) to see at which hours the model makes the largest errors, then write your interpretation here. `TODO`

### 4.6 Interpretation guide

- **LSTM clearly better than the baseline:** the model learned useful temporal and exogenous patterns beyond "copy the last hour".
- **LSTM similar to the baseline:** traffic is highly autocorrelated hour to hour, so the model may mostly be reproducing the last value. Consider removing the past-traffic feature for a harder task, or forecasting multiple hours ahead.
- **Large error at sudden changes:** typical for one-step forecasts around rush-hour transitions, accidents, or extreme weather.

### 4.7 Limitations and future work

- Data comes from one station on one highway, so results may not generalize.
- Interpolation over short gaps adds approximate values.
- Possible improvements: longer windows (48 or 168 hours), GRU or Bidirectional LSTM, multi-step forecasting, hyperparameter tuning, adding lag features from the same hour of the previous week.

---

## 5. Coding

The complete pipeline is also available as a notebook (`notebooks/lstm_traffic_volume.ipynb`). Blocks should be run in order.

### 5.1 Setup and data loading

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

df = pd.read_csv("Metro_Interstate_Traffic_Volume.csv")
df['date_time'] = pd.to_datetime(df['date_time'])
df = df.sort_values('date_time')
print(df.shape)
```

### 5.2 Cleaning and feature engineering

```python
# Duplicate timestamps and index
df = df.drop_duplicates(subset='date_time', keep='first').set_index('date_time')

# Outliers
df.loc[df['temp'] < 200, 'temp'] = np.nan
df['rain_1h'] = df['rain_1h'].clip(upper=df['rain_1h'].quantile(0.999))

# Regular hourly frequency and gap filling
df = df.asfreq('h')
num_cols = ['temp', 'rain_1h', 'snow_1h', 'clouds_all', 'traffic_volume']
df[num_cols] = df[num_cols].interpolate(method='time', limit=6)
df['weather_main'] = df['weather_main'].ffill(limit=6)
df['holiday'] = (df['holiday'].fillna('None') != 'None').astype(int)
df = df.dropna()

# Calendar features
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['month'] = df.index.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# One-hot weather
df = pd.get_dummies(df, columns=['weather_main'], dtype=int)
weather_cols = [c for c in df.columns if c.startswith('weather_main_')]

features = (['temp', 'rain_1h', 'snow_1h', 'clouds_all', 'holiday', 'is_weekend',
             'day_of_week', 'hour_sin', 'hour_cos', 'month_sin', 'month_cos']
            + weather_cols + ['traffic_volume'])
target = 'traffic_volume'
data = df[features].copy()
target_idx = features.index(target)
```

### 5.3 Split, scaling, sequences, model, training, evaluation

```python
# Chronological split and scaling (fit on train only)
n = len(data)
train_end, val_end = int(n * 0.70), int(n * 0.85)

feature_scaler = MinMaxScaler().fit(data.iloc[:train_end])
target_scaler = MinMaxScaler().fit(data[[target]].iloc[:train_end])
scaled = feature_scaler.transform(data)

# Sliding windows
WINDOW = 24

def make_sequences(arr, target_idx, window):
    X, y = [], []
    for i in range(window, len(arr)):
        X.append(arr[i - window:i])
        y.append(arr[i, target_idx])
    return np.array(X), np.array(y)

X, y = make_sequences(scaled, target_idx, WINDOW)
idx = np.arange(WINDOW, n)
X_train, y_train = X[idx < train_end], y[idx < train_end]
X_val,   y_val   = X[(idx >= train_end) & (idx < val_end)], y[(idx >= train_end) & (idx < val_end)]
X_test,  y_test  = X[idx >= val_end], y[idx >= val_end]

# Model
model = Sequential([
    Input(shape=(WINDOW, X_train.shape[2])),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation='relu'),
    Dense(1)
])
model.compile(optimizer='adam', loss='mse', metrics=['mae'])

# Training
early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=50, batch_size=64, callbacks=[early_stop], verbose=1)

# Evaluation on original scale
pred = model.predict(X_test)
y_pred = target_scaler.inverse_transform(pred).ravel()
y_true = target_scaler.inverse_transform(y_test.reshape(-1, 1)).ravel()

def report(name, yt, yp):
    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    r2 = r2_score(yt, yp)
    print(f"{name:<22} MAE={mae:8.2f}  RMSE={rmse:8.2f}  R2={r2:.4f}")

report("LSTM", y_true, y_pred)

prev = X_test[:, -1, target_idx]
y_naive = target_scaler.inverse_transform(prev.reshape(-1, 1)).ravel()
report("Baseline (previous hour)", y_true, y_naive)

model.save("lstm_traffic_volume.keras")
```

### 5.4 Optional: error analysis by hour

```python
test_index = data.index[WINDOW:][idx[idx >= val_end] - WINDOW]
err = pd.DataFrame({'actual': y_true, 'pred': y_pred}, index=test_index)
err['abs_error'] = (err['actual'] - err['pred']).abs()

err.groupby(err.index.hour)['abs_error'].mean().plot(kind='bar', figsize=(12, 4))
plt.title('Mean Absolute Error by Hour of Day'); plt.xlabel('Hour'); plt.ylabel('MAE')
plt.savefig('images/error_by_hour.png', bbox_inches='tight'); plt.show()
```

### 5.5 Saving figures for this README

Add `plt.savefig('images/<name>.png', bbox_inches='tight', dpi=150)` before `plt.show()` in each plotting block, and create the folder first with `import os; os.makedirs('images', exist_ok=True)`.

---

## 6. Repository Structure and How to Run

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── lstm_traffic_volume.ipynb
├── images/                  # figures used in this README
└── lstm_traffic_volume.keras  # trained model (optional)
```

**requirements.txt**

```
numpy
pandas
matplotlib
seaborn
scikit-learn
tensorflow
```

**Run**

1. Download `Metro_Interstate_Traffic_Volume.csv` from Kaggle and place it next to the notebook (the dataset is not redistributed here).
2. `pip install -r requirements.txt`
3. Open the notebook and run all cells in order (or run it in Google Colab).

---

## 7. References

- Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation, 9*(8), 1735-1780.
- Metro Interstate Traffic Volume dataset U(S) (original source: https://www.kaggle.com/datasets/anshtanwar/metro-interstate-traffic-volume, donated by Ansh Tanwar).
- TensorFlow/Keras documentation: https://www.tensorflow.org/api_docs/python/tf/keras
