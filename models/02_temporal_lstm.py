# Exploratory LSTM temporal model

#My first implementation of the LSTM sequence model during development
#I used this to validate the temporal modelling approach and confirm that the LSTM could produce positive R² on the 2021 test set
#This is an exploratory script. epochs=20 was used during testing
# The evaluation uses epochs=15 (see 04_model_comparison.py)
# Use 04_model_comparison.py for results

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input


players = pd.read_csv("data/fbref_FinalModel_no2017.csv")

players["Age"]    = pd.to_numeric(players["Age"],    errors="coerce")
players["Season"] = pd.to_numeric(players["Season"], errors="coerce")


agg = {             # Each row becomes one player in one season with summed performance metrics
    "Age": "mean",
    "Minutes": "sum",
    "xG": "sum",
    "Shots": "sum",
    "xA": "sum",
    "Touches_PenArea": "sum",
}

players = (
    players.groupby(["Player", "Season"], as_index=False)
           .agg(agg)
           .sort_values(["Player", "Season"])
)

# Shift xG forward by one season per player to create the prediction target
players["xG_Next"] = players.groupby("Player")["xG"].shift(-1)


# BUILDING TEMPORAL SEQUENCES 
# Sequence length of 2 was chosen as the minimum window given that many players only appear in 2-3 seasons as using 3+ would remove too much data

sequence_length = 2
features = ["Age", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]

X_sequences, y_targets, target_seasons = [], [], []

for player, group in players.groupby("Player"):
    group = group.sort_values("Season").dropna(subset=features + ["xG_Next"])

    if len(group) >= sequence_length:
        feature_values = group[features].values
        target_values  = group["xG_Next"].values
        seasons        = group["Season"].values

        for i in range(len(group) - sequence_length + 1):
            X_sequences.append(feature_values[i : i + sequence_length])
            y_targets.append(target_values[i + sequence_length - 1])
            target_seasons.append(seasons[i + sequence_length - 1])

X = np.array(X_sequences)
y = np.array(y_targets)
target_seasons = np.array(target_seasons)

print("Sequence shape:", X.shape)


# TRAIN / TEST SPLIT 
# Chronological split as it trains on sequences ending ≤2020, test on sequences ending 2021.

train_idx = target_seasons <= 2020
test_idx  = target_seasons == 2021

X_train, y_train = X[train_idx], y[train_idx]
X_test,  y_test  = X[test_idx],  y[test_idx]

print("Train sequences:", X_train.shape)
print("Test sequences: ", X_test.shape)

# Stores raw test data for naive baseline comparison
X_test_raw = X_test.copy()

# Scales using training statistics only, prevents leakage from test set
train_mean = X_train.mean(axis=(0, 1))
train_std  = X_train.std(axis=(0, 1))

X_train = (X_train - train_mean) / (train_std + 1e-8)
X_test  = (X_test  - train_mean) / (train_std + 1e-8)


# LSTM MODEL
# A single LSTM layer with 32 units
# compiled with an Adam optimiser and MAE loss

model = Sequential([
    Input(shape=(sequence_length, len(features))),
    LSTM(32),
    Dense(1)
])

model.compile(optimizer="adam", loss="mae")

# epochs=20 was used here during exploration but used 15 in evaluation
model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=1)


#LSTM EVALUATION 

pred = model.predict(X_test).flatten()

lstm_mae  = mean_absolute_error(y_test, pred)
lstm_rmse = np.sqrt(mean_squared_error(y_test, pred))
lstm_r2   = r2_score(y_test, pred)

naive_pred = X_test_raw[:, -1, features.index("xG")]

print("\nNaive Baseline (Test = 2021)")
print("MAE:", round(mean_absolute_error(y_test, naive_pred), 3))
print("R2 :", round(r2_score(y_test, naive_pred), 3))

print("\nLSTM Results (Test = 2021)")
print("MAE :", round(lstm_mae, 3))
print("RMSE:", round(lstm_rmse, 3))
print("R2  :", round(lstm_r2, 3))
