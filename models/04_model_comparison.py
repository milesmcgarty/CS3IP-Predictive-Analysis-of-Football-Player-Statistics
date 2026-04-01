#  Model comparison 

# This is the official evaluation script for the project
# All reported results (MAE, R²) in the final report are taken from this file


# Models compared:
#  Naive persistence baseline
#  Linear Regression
#   XGBoost (gradient boosted trees)
#  LSTM (temporal sequence model)

# Evaluation: Train on seasons <= 2020, test on 2021 

# XGBoost hyperparameters are identical to those used in my GUI - streamlit_gui.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input

import shap


players = pd.read_csv("data/fbref_FinalModel_no2017.csv")

players["Age"]    = pd.to_numeric(players["Age"],    errors="coerce")
players["Season"] = pd.to_numeric(players["Season"], errors="coerce")


# STATIC MODELS: 
# These models use a single season snapshot to predict next-season xG

features_static = ["Age", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]
target = "xG_Next"

train_static = players[players["Season"] <= 2020].copy()
test_static  = players[players["Season"] == 2021].copy()

train_static = train_static.dropna(subset=features_static + [target])
test_static  = test_static.dropna(subset=features_static + [target])

X_train_s = train_static[features_static].apply(pd.to_numeric, errors="coerce")
X_test_s  = test_static[features_static].apply(pd.to_numeric, errors="coerce")
y_train_s = pd.to_numeric(train_static[target], errors="coerce")
y_test_s  = pd.to_numeric(test_static[target],  errors="coerce")

# Drops any rows that became NaN after coercion
X_train_s = X_train_s.dropna()
X_test_s  = X_test_s.dropna()
y_train_s = y_train_s.loc[X_train_s.index]
y_test_s  = y_test_s.loc[X_test_s.index]

print(f"Static train rows: {len(X_train_s)} | Test rows: {len(X_test_s)}")

# Naive
naive_pred = X_test_s["xG"]
naive_mae  = mean_absolute_error(y_test_s, naive_pred)
naive_r2   = r2_score(y_test_s, naive_pred)

# LR
lin = LinearRegression()
lin.fit(X_train_s, y_train_s)
lin_pred = lin.predict(X_test_s)
lin_mae  = mean_absolute_error(y_test_s, lin_pred)
lin_r2   = r2_score(y_test_s, lin_pred)

# XGBoost
xgb = XGBRegressor(
    n_estimators=200,      # number of boosting trees
    max_depth=4,           # max depth per tree
    learning_rate=0.05,    # small learning rate for stable convergence
    subsample=0.8,         # each tree sees 80% of training rows
    colsample_bytree=0.8,  # each tree sees 80% of features
    random_state=42
)
xgb.fit(X_train_s, y_train_s)
xgb_pred = xgb.predict(X_test_s)
xgb_mae  = mean_absolute_error(y_test_s, xgb_pred)
xgb_r2   = r2_score(y_test_s, xgb_pred)


#  SHAP ANALYSISS 
# SHAP values each feature's contribution to individual predictions

background    = X_train_s.sample(n=min(200, len(X_train_s)), random_state=42)
explainer     = shap.Explainer(xgb.predict, background)
X_test_sample = X_test_s.sample(n=min(500, len(X_test_s)), random_state=42)
shap_values   = explainer(X_test_sample)

print("\nSHAP Feature Importance (XGBoost — xG_Next prediction)")
shap.plots.bar(shap_values, max_display=10)
plt.show()


#  LSTM TEMPORAL MODEL 
# The LSTM uses sequences of 2 consecutive seasons to capture temporal patterns that single-season models cannot detect

agg = {
    "Age": "mean",
    "Minutes": "sum",
    "xG": "sum",
    "Shots": "sum",
    "xA": "sum",
    "Touches_PenArea": "sum",
}

players_ts = (
    players.groupby(["Player", "Season"], as_index=False)
           .agg(agg)
           .sort_values(["Player", "Season"])
)

players_ts["xG_Next"] = players_ts.groupby("Player")["xG"].shift(-1)

sequence_length = 2
features_ts = ["Age", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]

X_sequences, y_sequences, target_seasons = [], [], []

for player, group in players_ts.groupby("Player"):
    group = group.sort_values("Season").dropna(subset=features_ts + ["xG_Next"])

    if len(group) >= sequence_length:
        f_vals  = group[features_ts].values
        t_vals  = group["xG_Next"].values
        seasons = group["Season"].values

        for i in range(len(group) - sequence_length + 1):
            X_sequences.append(f_vals[i : i + sequence_length])
            y_sequences.append(t_vals[i + sequence_length - 1])
            target_seasons.append(seasons[i + sequence_length - 1])

X_ts = np.array(X_sequences)
y_ts = np.array(y_sequences)
target_seasons = np.array(target_seasons)

train_idx = target_seasons <= 2020
test_idx  = target_seasons == 2021

X_train_ts, y_train_ts = X_ts[train_idx], y_ts[train_idx]
X_test_ts,  y_test_ts  = X_ts[test_idx],  y_ts[test_idx]

print(f"\nLSTM train sequences: {X_train_ts.shape} | Test: {X_test_ts.shape}")

# Scales using training statistics only
mean = X_train_ts.mean(axis=(0, 1))
std  = X_train_ts.std(axis=(0, 1))

X_train_ts = (X_train_ts - mean) / (std + 1e-8)
X_test_ts  = (X_test_ts  - mean) / (std + 1e-8)

model = Sequential([
    Input(shape=(sequence_length, len(features_ts))),
    LSTM(32),
    Dense(1)
])
model.compile(optimizer="adam", loss="mae")
model.fit(X_train_ts, y_train_ts, epochs=15, batch_size=32, verbose=0)

lstm_pred = model.predict(X_test_ts).flatten()
lstm_mae  = mean_absolute_error(y_test_ts, lstm_pred)
lstm_r2   = r2_score(y_test_ts, lstm_pred)


#  FINAL COMPARISON TABLE 

results = pd.DataFrame({
    "Model": ["Naive", "Linear Regression", "XGBoost", "LSTM"],
    "MAE":   [naive_mae, lin_mae, xgb_mae, lstm_mae],
    "R2":    [naive_r2,  lin_r2,  xgb_r2,  lstm_r2],
})

print("\n Model Comparison — Predicting xG_Next (Test = 2021)")
print(results.sort_values("MAE").to_string(index=False))
