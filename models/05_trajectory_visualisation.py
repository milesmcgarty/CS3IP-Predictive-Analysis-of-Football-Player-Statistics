# Generates a multi-season xG forecast for a specified player using recursive LSTM prediction. Each predicted xG value is fed back as input the next step, simulating a career trajectory

# This script trains the LSTM on ALL available seasons (not just ≤2020) to maximise the data available for forecasting into future unseen seasons
# This is distinct from 04_model_comparison.py which holds out 2021 for evaluation
# To use: change PLAYER_NAME to any player in the dataset and run the script.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input


# SETTINGS 
# Change PLAYER_NAME to generate a forecast for a different player
# Recommended players: Jamal Musiala, Florian Wirtz, Phil Foden - Young players within the range below
# (Players with xG in the 3-8 range produce the most reliable forecasts)

PLAYER_NAME    = "Jamal Musiala"
FORECAST_YEARS = 5
SEQUENCE_LENGTH = 2
FEATURES = ["Age", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]


players = pd.read_csv("data/fbref_FinalModel_no2017.csv")
players["Age"]    = pd.to_numeric(players["Age"],    errors="coerce")
players["Season"] = pd.to_numeric(players["Season"], errors="coerce")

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


#  BUILD SEQUENCES 

X_sequences, y_targets, target_seasons = [], [], []

for player, group in players_ts.groupby("Player"):
    group = group.sort_values("Season").dropna(subset=FEATURES + ["xG_Next"])

    if len(group) >= SEQUENCE_LENGTH:
        f_vals  = group[FEATURES].values
        t_vals  = group["xG_Next"].values
        seasons = group["Season"].values

        for i in range(len(group) - SEQUENCE_LENGTH + 1):
            X_sequences.append(f_vals[i : i + SEQUENCE_LENGTH])
            y_targets.append(t_vals[i + SEQUENCE_LENGTH - 1])
            target_seasons.append(seasons[i + SEQUENCE_LENGTH - 1])

X = np.array(X_sequences)
y = np.array(y_targets)
target_seasons = np.array(target_seasons)

print("Training sequence shape:", X.shape)







# Scaler is fitted on training seasons only (≤2020) to prevent data leakage
# even though the model is trained on all sequences for forecasting purposes

train_mask = target_seasons <= 2020
train_mean = X[train_mask].mean(axis=(0, 1))
train_std  = X[train_mask].std(axis=(0, 1))

X_scaled = (X - train_mean) / (train_std + 1e-8)





#  TRAIN LSTM 
# Model trained on all available sequences to maximise forecasting capability

model = Sequential([
    Input(shape=(SEQUENCE_LENGTH, len(FEATURES))),
    LSTM(32),
    Dense(1)
])
model.compile(optimizer="adam", loss="mae")
model.fit(X_scaled, y, epochs=15, batch_size=32, verbose=1)


#  GET PLAYER HISTORY 

p = players_ts[players_ts["Player"] == PLAYER_NAME].sort_values("Season").copy()

if len(p) < SEQUENCE_LENGTH:
    raise ValueError(f"Not enough seasons for {PLAYER_NAME} — needs at least {SEQUENCE_LENGTH}.")

p = p[["Season"] + FEATURES].dropna()

if len(p) < SEQUENCE_LENGTH:
    raise ValueError(f"Not enough complete feature rows for {PLAYER_NAME} after dropping NaNs.")


# RECURSIVE FORECAST 
# Each predicted xG is fed back as the xG input for the next step
# Volume features (Shots, xA, Touches_PenArea) are adjusted using derived age-band growth factors from 06_age_analysis.py
# Minutes are held constant, the simplest defensible assumption

history     = p.copy()
last_season = int(history["Season"].max())
last_minutes = float(history.tail(1)["Minutes"].values[0])

window = history.tail(SEQUENCE_LENGTH)[FEATURES].values.astype(float)

pred_years, pred_xg = [], []

for step in range(1, FORECAST_YEARS + 1):
    window_scaled = (window - train_mean) / (train_std + 1e-8)
    window_scaled = window_scaled.reshape(1, SEQUENCE_LENGTH, len(FEATURES))

    y_hat = float(model.predict(window_scaled, verbose=0).flatten()[0])

    prev     = window[-1].copy()
    next_age = prev[FEATURES.index("Age")] + 1




    # Age-band growth factors derived from 06_age_analysis.py

    # Under 25: +8.3% median xG growth

    # 25-28:    -5.7% decline

    # Over 28:  -4.1% decline


    if next_age <= 24:
        gf = 1.083
    elif next_age <= 28:
        gf = 0.943
    else:
        gf = 0.959

    next_row = np.array([
        next_age,
        last_minutes,
        y_hat,
        prev[FEATURES.index("Shots")]          * gf,
        prev[FEATURES.index("xA")]             * gf,
        prev[FEATURES.index("Touches_PenArea")] * gf,
    ], dtype=float)

    pred_years.append(last_season + step)
    pred_xg.append(y_hat)
    window = np.vstack([window[1:], next_row])


#  PLOTTIN

fig, ax = plt.subplots(figsize=(9, 4))

ax.plot(history["Season"], history["xG"],
        marker="o", color="steelblue", linewidth=2, label="Actual xG (recorded)")

# connector between last actual and first forecast
ax.plot(
    [history["Season"].iloc[-1], pred_years[0]],
    [history["xG"].iloc[-1],     pred_xg[0]],
    color="darkorange", linewidth=2, linestyle="--"
)

ax.plot(pred_years, pred_xg,
        marker="o", color="darkorange", linewidth=2, linestyle="--",
        label=f"LSTM Forecast ({FORECAST_YEARS} seasons)")

ax.axvline(x=history["Season"].iloc[-1] + 0.5,
           color="grey", linestyle=":", linewidth=1.2, label="Forecast boundary")

ax.set_xlabel("Season")
ax.set_ylabel("Total xG")
ax.set_title(f"xG Trajectory + LSTM Forecast — {PLAYER_NAME}")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()

print("\nForecast values:")
for yr, val in zip(pred_years, pred_xg):
    print(f"  {yr}: {val:.2f}")
