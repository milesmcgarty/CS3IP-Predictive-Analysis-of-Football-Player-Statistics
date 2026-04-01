# Exploratory rolling temporal evaluation

# Tests whether the LSTM generalises across multiple test years using a rolling evaluation strategy (train up to year N-1, test on year N)
# This was used to validate that the 2021 test year was representative and that results were not specific to a single evaluation point
 # Use 04_model_comparison.py for official results.

import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input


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

players = (
    players.groupby(["Player", "Season"], as_index=False)
           .agg(agg)
           .sort_values(["Player", "Season"])
)

players["xG_Next"] = players.groupby("Player")["xG"].shift(-1)


#  TEMPORAL SEQUENCES 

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


#  ROLLING EVALUATION 
# For each test year: train on all prior seasons, then test on that year.
# A new model is trained for each fold to avoid leakage

test_years = [2021, 2022]

mae_scores, rmse_scores, r2_scores = [], [], []

for year in test_years:
    print(f"\n========== Test Year: {year} ==========")

    train_idx = target_seasons < year
    test_idx  = target_seasons == year

    X_train, y_train = X[train_idx], y[train_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    print("Train sequences:", X_train.shape)
    print("Test sequences: ", X_test.shape)

    X_test_raw = X_test.copy()

    # Scales using this fold's training data only
    train_mean = X_train.mean(axis=(0, 1))
    train_std  = X_train.std(axis=(0, 1))

    X_train = (X_train - train_mean) / (train_std + 1e-8)
    X_test  = (X_test  - train_mean) / (train_std + 1e-8)

    model = Sequential([
        Input(shape=(sequence_length, len(features))),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mae")
    model.fit(X_train, y_train, epochs=20, batch_size=32, verbose=0)

    pred = model.predict(X_test).flatten()

    fold_mae  = mean_absolute_error(y_test, pred)
    fold_rmse = np.sqrt(mean_squared_error(y_test, pred))
    fold_r2   = r2_score(y_test, pred)

    naive_pred = X_test_raw[:, -1, features.index("xG")]
    naive_mae  = mean_absolute_error(y_test, naive_pred)

    print("Naive MAE:", round(naive_mae, 3))
    print("LSTM MAE :", round(fold_mae, 3))
    print("LSTM RMSE:", round(fold_rmse, 3))
    print("LSTM R2  :", round(fold_r2, 3))

    mae_scores.append(fold_mae)
    rmse_scores.append(fold_rmse)
    r2_scores.append(fold_r2)


print("\n========== Average Across Years ==========")
print("Avg MAE :", round(np.mean(mae_scores), 3))
print("Avg RMSE:", round(np.mean(rmse_scores), 3))
print("Avg R2  :", round(np.mean(r2_scores), 3))
