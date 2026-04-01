# 01_baseline.py — Exploratory baseline models

# These models were experimental steps that informed the final decision to use 6 features without Age_sq in the canonical 04_model_comparison.py
# This is NOT the final evaluation script. Results here differ slightly from 04_model_comparison.py due to the additional Age_sq feature and
# the extra Goals_Next drop filter. Use 04_model_comparison.py for the official results alongisde the GUI.

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from xgboost import XGBRegressor


players = pd.read_csv("data/fbref_FinalModel_no2017.csv")

# This ensures the players age is numeric as FBref sometimes stores it as a string
players["Age"] = pd.to_numeric(players["Age"], errors="coerce")

print("Loaded dataset")
print("Shape:", players.shape)
print("\nColumns:", players.columns.tolist())
print("\nSeasons in data:", sorted(players["Season"].unique()))


# TRAIN / TEST SPLIT 
# Trains on seasons up to and including 2020, test on 2021
# This reflects a real forecasting scenariom, where the model only sees the past data
# xG_Next for a 2021 row contains the player's actual 2022 xG

train = players[players["Season"] <= 2020]
test  = players[players["Season"] == 2021]

print("\nTrain rows:", len(train))
print("Test rows:", len(test))

# Drops rows where next-season targets are missing
# Goals_Next drop is kept here for exploratory consistency but is not used in the final 04_model_comparison.py)

train = train.dropna(subset=["xG_Next", "Goals_Next"])
test  = test.dropna(subset=["xG_Next", "Goals_Next"])

print("\nAfter dropping missing targets:")
print("Train rows:", len(train))
print("Test rows:", len(test))


# NAIVE BASELINE 
# Predict next season = this season    
# This is the lower bound for all ML models, whjich they must beat

test = test.copy()
test["xG_pred_naive"]    = test["xG"]
test["Goals_pred_naive"] = test["Goals"]


def mae(actual, pred):
    return float(np.mean(np.abs(actual - pred)))

def rmse(actual, pred):
    return float(np.sqrt(np.mean((actual - pred) ** 2)))

def r2(actual, pred):
    return float(r2_score(actual, pred))


xg_mae      = mae(test["xG_Next"], test["xG_pred_naive"])
xg_rmse     = rmse(test["xG_Next"], test["xG_pred_naive"])
xg_r2_naive = r2(test["xG_Next"], test["xG_pred_naive"])

goals_mae  = mae(test["Goals_Next"], test["Goals_pred_naive"])
goals_rmse = rmse(test["Goals_Next"], test["Goals_pred_naive"])

print("\nNaive Baseline (Test = 2021)")
print("xG  | MAE:", round(xg_mae, 3), "| RMSE:", round(xg_rmse, 3), "| R2:", round(xg_r2_naive, 3))
print("Gls | MAE:", round(goals_mae, 3), "| RMSE:", round(goals_rmse, 3))


#  FEATURE SET (EXPLORATORY — includes Age_sq) 

# Age_sq was tested to capture non-linear ageing effects

# It was found to provide no meaningful improvement and was dropped in the final 04_model_comparison.py

train = train.copy()
test  = test.copy()
train["Age_sq"] = train["Age"] ** 2
test["Age_sq"]  = test["Age"] ** 2

features = ["Age", "Age_sq", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]
target   = "xG_Next"

train_ml = train.dropna(subset=features + [target]).copy()
test_ml  = test.dropna(subset=features + [target]).copy()

print("\nML train rows:", len(train_ml))
print("ML test rows:", len(test_ml))

X_train = train_ml[features]
y_train = train_ml[target]
X_test  = test_ml[features]
y_test  = test_ml[target]


#  LINEAR REGRESSION 

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
xg_pred_linear = linear_model.predict(X_test)

print("\nLinear Regression Results (xG)")
print("MAE :", round(mae(y_test, xg_pred_linear), 3))
print("RMSE:", round(rmse(y_test, xg_pred_linear), 3))
print("R2  :", round(r2(y_test, xg_pred_linear), 3))
print("(Naive MAE for comparison:", round(xg_mae, 3), ")")


#  RIDGE REGRESSION 
# Tested regularisation to see if it improved on standard linear regression
# Ridge produced identical results, which suggested no overfitting in the linear model

ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train, y_train)
xg_pred_ridge = ridge_model.predict(X_test)

print("\nRidge Regression Results (xG)")
print("MAE :", round(mae(y_test, xg_pred_ridge), 3))
print("RMSE:", round(rmse(y_test, xg_pred_ridge), 3))
print("R2  :", round(r2(y_test, xg_pred_ridge), 3))


#  RANDOM FOREST 
# Random Forest was tested to check if non-linear tree models improve on linear
# It did not outperform linear regression on this dataset, suggesting the
# relationship between features and xG_Next is largely linear at single-season level

forest_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
forest_model.fit(X_train, y_train)
xg_pred_forest = forest_model.predict(X_test)

print("\nRandom Forest Results (xG)")
print("MAE :", round(mae(y_test, xg_pred_forest), 3))
print("RMSE:", round(rmse(y_test, xg_pred_forest), 3))
print("R2  :", round(r2(y_test, xg_pred_forest), 3))


#  XGBOOST 
# XGBoost was the strongest performing model in exploratory tests
# was carried forward to 04_model_comparison.py

xgb_model = XGBRegressor(
    n_estimators=200,      # this is the number of boosting trees
    max_depth=4,           # this is the max depth per tree which limits overfitting
    learning_rate=0.05,    # this is the small learning rate for stable convergence
    subsample=0.8,         # each tree sees 80% of training rows
    colsample_bytree=0.8,  # each tree sees 80% of features
    random_state=42
)

xgb_model.fit(X_train, y_train)
xg_pred_xgb = xgb_model.predict(X_test)

print("\nXGBoost Results (xG)")
print("MAE :", round(mae(y_test, xg_pred_xgb), 3))
print("RMSE:", round(rmse(y_test, xg_pred_xgb), 3))
print("R2  :", round(r2_score(y_test, xg_pred_xgb), 3))


#  XGBOOST FEATURE IMPORTANCE 

importance_df = pd.DataFrame({
    "Feature":    features,
    "Importance": xgb_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nXGBoost Feature Importance (xG prediction)")
print(importance_df.to_string(index=False))
