# I used a Streamlit GUI used to demonstrate the models built in the project
# It combines the baseline models, LSTM temporal model, and trajectory forecasting into a simple GUI
# To run "streamlit run gui/streamlit_gui.py" in the terminal, itll open in your browser

import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import shap
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input

st.set_page_config(page_title="Football Player Statistics Predictor", layout="wide")

DATA_PATH = "data/fbref_FinalModel_no2017.csv"
STATIC_FEATURES = ["Age", "Minutes", "xG", "Shots", "xA", "Touches_PenArea"]
SEQUENCE_LENGTH = 2


# DATA LOADING 

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")

    df["Season"] = pd.to_numeric(df["Season"], errors="coerce")

    return df


# Then aggregating to one row per player-season for temporal modelling
@st.cache_data
def build_player_season(df: pd.DataFrame) -> pd.DataFrame:

    agg = {
        "Age": "mean",
        "Minutes": "sum",
        "xG": "sum",
        "Shots": "sum",
        "xA": "sum",
        "Touches_PenArea": "sum",
    }
    ps = (

        df.groupby(["Player", "Season"], as_index=False)

        .agg(agg)

        .sort_values(["Player", "Season"])
    )
    ps["xG_Next"] = ps.groupby("Player")["xG"].shift(-1)

    return ps


#  MODEL TRAINING 

# Baseline static models, trained on seasons <= 2020, evaluated on 2021

@st.cache_resource
def train_static_models(df: pd.DataFrame):

    train = df[df["Season"] <= 2020].copy()
    test  = df[df["Season"] == 2021].copy()

    train = train.dropna(subset=STATIC_FEATURES + ["xG_Next"])
    test  = test.dropna(subset=STATIC_FEATURES + ["xG_Next"])

    X_train = train[STATIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    y_train = pd.to_numeric(train["xG_Next"], errors="coerce")
    X_test  = test[STATIC_FEATURES].apply(pd.to_numeric, errors="coerce")
    y_test  = pd.to_numeric(test["xG_Next"], errors="coerce")


    X_train = X_train.dropna()
    y_train = y_train.loc[X_train.index]
    X_test  = X_test.dropna()
    y_test  = y_test.loc[X_test.index]

    linear = LinearRegression()
    linear.fit(X_train, y_train)

    xgb = XGBRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )

    xgb.fit(X_train, y_train)



    # Naive baseline: predicting that the next-season xG = current season xG

    results = pd.DataFrame({
        "Model": ["Naive", "Linear Regression", "XGBoost"],
        "MAE": [
            mean_absolute_error(y_test, X_test["xG"]),
            mean_absolute_error(y_test, linear.predict(X_test)),
            mean_absolute_error(y_test, xgb.predict(X_test)),
        ],
        "R2": [
            r2_score(y_test, X_test["xG"]),
            r2_score(y_test, linear.predict(X_test)),
            r2_score(y_test, xgb.predict(X_test)),
        ],
    })

    return linear, xgb, results, X_train, X_test, y_test




# LSTM temporal model — uses sequences of 2 seasons to predict next-season xG

@st.cache_resource
def train_lstm(player_season: pd.DataFrame):

    features = STATIC_FEATURES

    X_sequences, y_targets, target_seasons = [], [], []

    for _, group in player_season.groupby("Player"):
        group = group.sort_values("Season").dropna(subset=features + ["xG_Next"])
        if len(group) >= SEQUENCE_LENGTH:
            f_vals  = group[features].values
            t_vals  = group["xG_Next"].values
            seasons = group["Season"].values
            for i in range(len(group) - SEQUENCE_LENGTH + 1):
                X_sequences.append(f_vals[i : i + SEQUENCE_LENGTH])
                y_targets.append(t_vals[i + SEQUENCE_LENGTH - 1])
                target_seasons.append(seasons[i + SEQUENCE_LENGTH - 1])

    X = np.array(X_sequences)

    y = np.array(y_targets)

    target_seasons = np.array(target_seasons)

    train_idx = target_seasons <= 2020
    test_idx  = target_seasons == 2021

    X_train, y_train = X[train_idx], y[train_idx]
    X_test,  y_test  = X[test_idx],  y[test_idx]

    mean = X_train.mean(axis=(0, 1))
    std  = X_train.std(axis=(0, 1))

    X_train_s = (X_train - mean) / (std + 1e-8)
    X_test_s  = (X_test  - mean) / (std + 1e-8)

    model = Sequential([
        Input(shape=(SEQUENCE_LENGTH, len(features))),
        LSTM(32),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mae")
    model.fit(X_train_s, y_train, epochs=15, batch_size=32, verbose=0)

    pred = model.predict(X_test_s, verbose=0).flatten()
    lstm_results = {
        "MAE": mean_absolute_error(y_test, pred),
        "R2":  r2_score(y_test, pred),
    }

    return model, mean, std, lstm_results





#  RECURSIVE FORECAST MODEL

def recursive_forecast(player_name, player_season, model, mean, std, years=4):
    history = (
        player_season[player_season["Player"] == player_name]
        .sort_values("Season")
        .copy()
    )
    history = history[["Season"] + STATIC_FEATURES].dropna()

    if len(history) < SEQUENCE_LENGTH:
        return None, None

    window       = history.tail(SEQUENCE_LENGTH)[STATIC_FEATURES].values.astype(float)
    last_season  = int(history["Season"].max())
    last_minutes = float(history.tail(1)["Minutes"].values[0])

    pred_years, pred_xg = [], []

    for step in range(1, years + 1):
        window_s = (window - mean) / (std + 1e-8)
        window_s = window_s.reshape(1, SEQUENCE_LENGTH, len(STATIC_FEATURES))
        y_hat = float(model.predict(window_s, verbose=0).flatten()[0])

        prev     = window[-1].copy()
        next_age = prev[0] + 1

        # I derived age-band growth factors from 06_age_analysis.py

        # Which found that Under 25: +8.3% growth | 25-28: -5.7% decline | Over 28: -4.1% decline
        #simple if elif statement to work that out

        if next_age <= 24:
            gf = 1.083
        elif next_age <= 28:
            gf = 0.943
        else:
            gf = 0.959

        next_row = np.array(
            [next_age, last_minutes, y_hat, prev[3] * gf, prev[4] * gf, prev[5] * gf],
            dtype=float,
        )

        pred_years.append(last_season + step)
        pred_xg.append(y_hat)
        window = np.vstack([window[1:], next_row])

    return history, pd.DataFrame({"Season": pred_years, "Forecast_xG": pred_xg})





#  GUI LAYOUT 

st.title("Predictive Analysis of Football Player Statistics")
st.caption(
    "This interface demonstrates the machine learning models developed to predict "
    "next-season expected goals (xG) and  player performance trajectories."
)

df            = load_data()
player_season = build_player_season(df)

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Select page",
        [
            "Overview",
            "Feature Importance",
            "Static Prediction (LR / XGBoost)",
            "Player Trajectory Forecast (LSTM)",
            "Player Comparison (LSTM)",
        ],
    )





# PAGE 1: OVERVIEW 

if page == "Overview":
    st.subheader("Project Overview")

    st.info(
    "**What is xG?** Expected goals (xG) estimates the probability of a shot, which then results "
    "in a goal based on the shots location, angle, and defensive pressure. Unlike using raw goals, "
    "xG measures the quality of a chance created, which in turn makes it a more stable indicator "
    "of attacking performance, and also a better target for player prediction."
    )

    st.success(
    "**Why predict xG rather than goals?** Goals are subject to finishing variance, "
    "a player can score more or fewer than their underlying performance suggests. "
    "xG removes this data noise and provides a cleaner idea for forecasting."
    )

    st.markdown("### Models Evaluated")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Naive Persistence**")
        st.caption("Baseline, this model assumes next season xG equals current season xG")
        st.markdown("**Linear Regression**")
        st.caption("This estimates a linear relationship between features and xG_Next")
    with col2:
        st.markdown("**XGBoost**")
        st.caption("XGBoost is gradient-boosted trees capturing non-linear feature interaction")
        st.markdown("**LSTM**")
        st.caption("A recurrent neuraal network using 2-season sequences to model temporal development")

    st.caption("All models are then trained on seasons ≤ 2020, evaluated on the 2021 season.")
    

    st.subheader("My Dataset Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total rows", f"{len(df):,}")
    c2.metric("Total Unique players", f"{df['Player'].nunique():,}")
    c3.metric(
        "Seasons",
        ", ".join(map(str, sorted(df["Season"].dropna().unique().astype(int)))),
    )

    st.write("Sample of modelling data (each row = one player in one season)")
    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Model Comparison, Predicting next-season xG (Test = 2021 season)")
    st.caption(
        "MAE = Mean Absolute Error in xG units (the lower the better) "
        "R2 = proportion of variance in xG_Next explained by the specific model (higher is better, max 1.0)"
    )

    _, _, static_results, _, _, _ = train_static_models(df)
    _, _, _, lstm_results         = train_lstm(player_season)

    comp = pd.concat(
        [
            static_results,
            pd.DataFrame([{
                "Model": "LSTM",
                "MAE":   lstm_results["MAE"],
                "R2":    lstm_results["R2"],
            }]),
        ],
        ignore_index=True,
    )
    st.dataframe(comp.sort_values("MAE").reset_index(drop=True), use_container_width=True)

    st.info(
        "XGBoost achieves the lowest MAE (which suggests it's the most accurate at single-season xG predictions) "
        "LSTM achieves the highest R2 (which suggests it's the best at explaining variance in player trajectories) "
        "Both outperform the naive baseline, confirming that multi-feature modelling "
        "captures signal beyond simple performance persistence."
    )







#  PAGE 2: FEATURE IMPORTANCE 

elif page == "Feature Importance":
    st.subheader("Feature Importance — XGBoost xG Prediction")
    st.write(
        "The charts below shows which input features contribute the most to the XGBoost "
        "model's prediction of **next-season xG**. "
        "**Gain-based importance** measures how much each feature reduces prediction "
        "error across all decision-tree splits. "
        "**SHAP values** show the average magnitude of each feature's impact on "
        "individual predictions, providing a confirmation of the ranking."
    )

    _, xgb, _, X_train, X_test, _ = train_static_models(df)

    # Gain-based importance
    st.markdown("### Gain-Based Feature Importance")
    st.caption("The Higher the gain = greater reduction in xG prediction error across all XGBoost tree splits")

    importance_df = pd.DataFrame({
        "Feature":    STATIC_FEATURES,
        "Importance": xgb.feature_importances_,
    }).sort_values("Importance", ascending=True)

    fig1, ax1 = plt.subplots(figsize=(7, 4))
    bars = ax1.barh(importance_df["Feature"], importance_df["Importance"], color="steelblue")
    ax1.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax1.set_xlabel("Importance (gain)")
    ax1.set_title("XGBoost Feature Importance — Predicting next-season xG (Gain)")
    ax1.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    st.info(
        "Current season xG is the dominant predictor of next-season xG, "
        "followed by penalty-area touches and shots. Age contributes minimally "
        "in a single-season context — which supports using the LSTM model to "
        "capture the age-related development and decline across multiple seasons."
    )

    # SHAP importance
    st.markdown("### SHAP Feature Importance")
    st.caption(
        "SHAP (SHapley Additive exPlanations) values measure the average contribution "
        "of each feature to individual xG predictions. Results are fairly consistent with the "
        "gain ranking above."
    )

    with st.spinner("Finding SHAP values "):
        X_sample    = X_test.sample(n=min(200, len(X_test)), random_state=42)
        explainer   = shap.Explainer(xgb.predict, X_sample)
        shap_values = explainer(X_sample).values

    mean_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({
        "Feature":     STATIC_FEATURES,
        "Mean |SHAP|": mean_shap,
    }).sort_values("Mean |SHAP|", ascending=True)

    fig2, ax2 = plt.subplots(figsize=(7, 4))
    bars2 = ax2.barh(shap_df["Feature"], shap_df["Mean |SHAP|"], color="darkorange")
    ax2.bar_label(bars2, fmt="%.3f", padding=3, fontsize=9)
    ax2.set_xlabel("Mean |SHAP value| (average impact on predicted xG_Next)")
    ax2.set_title("SHAP Feature Importance — Impact on xG_Next Prediction")
    ax2.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    with st.expander("View raw importance values"):
        combined = importance_df.sort_values("Importance", ascending=False).copy()
        combined["Mean |SHAP|"] = (
            shap_df.set_index("Feature")
            .reindex(combined["Feature"])["Mean |SHAP|"]
            .values
        )
        st.dataframe(combined.reset_index(drop=True), use_container_width=True)


#  PAGE 3: STATIC 1 SEASON PREDICTION 

elif page == "Static Prediction (LR / XGBoost)":

    st.subheader("Short-Term Prediction, predicting Next-Season xG")

    st.write(
        "This page predicts a player's **expected goals (xG) in the following season** "
        "showing a single-season predictsaion of their statistics "
        "xG measures the quality of chances a player creates or converts, by "
        "predicting it, it allows clubs to forecast attacking output independently of "
        "finishing variance."
    )
    st.caption(
        "Two static models are available: Linear Regression and XGBoost. "
        "Both are trained on seasons <= 2020 using six features, and tested on the "
        "held-out 2021 season. These models use one season of data only and they do not "
        "model how performance evolves over time. For multi-season trajectory forecasting, "
        "see the Trajectory Forecast (LSTM) page."
    )

    linear, xgb, _, _, _, _ = train_static_models(df)

    col1, col2 = st.columns(2)
    with col1:
        player = st.selectbox("Select a player", sorted(df["Player"].dropna().unique()))
    with col2:
        season = st.selectbox(
            "Select input season",
            sorted(df[df["Player"] == player]["Season"].dropna().unique()),
        )

    model_name = st.radio(
        "Prediction model",
        ["Linear Regression", "XGBoost"],
        horizontal=True,
    )

    row = df[(df["Player"] == player) & (df["Season"] == season)].copy()
    row = row.dropna(subset=STATIC_FEATURES)

    if row.empty:
        st.warning("No feature data available for this player-season.")
    else:
        X_input = row[STATIC_FEATURES]
        pred = (
            linear.predict(X_input)[0]
            if model_name == "Linear Regression"
            else xgb.predict(X_input)[0]
        )

        st.metric(
            label=f"Predicted xG for {int(season) + 1} season ({model_name})",
            value=f"{pred:.2f}",
        )
        st.write("Input features used for this prediction:")
        st.dataframe(row[["Player", "Season"] + STATIC_FEATURES], use_container_width=True)


#  PAGE 4: PLAYER TRAJECTORY FORECAST 

elif page == "Player Trajectory Forecast (LSTM)":
    st.subheader("Multi-Season xG Trajectory Forecast using LSTM")
    st.write(
        "This page uses a **Long Short-Term Memory (LSTM)** recurrent neural network "
        "to forecast a player's **expected goals (xG)** across multiple future seasons. "
        "The LSTM is trained on sequences of two consecutive seasons, allowing it to "
        "capture temporal patterns in player development that single-season models cannot. "
        "This is the key distinction from the previous static models on the previous page."
    )
    st.caption(
        "The solid blue line shows the player's actual recorded xG from the dataset. "
        "The dashed orange line shows the LSTM forecast — this is a prediction, not recorded data. "
        "The dotted vertical line marks the boundary between recorded history and forecast. "
        "Forecast values incorporate empirically derived age-band growth factors "
        "(under 25: +8.3% | 25-28: -5.7% | over 28: -4.1%) derived from the dataset."
    )

    lstm_model, mean, std, lstm_results = train_lstm(player_season)

    col1, col2 = st.columns(2)
    with col1:
        player = st.selectbox(
            "Select player",
            sorted(player_season["Player"].dropna().unique()),
        )
    with col2:
        years = st.slider("Forecast horizon (seasons)", min_value=2, max_value=5, value=4)

    history, forecast = recursive_forecast(player, player_season, lstm_model, mean, std, years)

    if history is None:
        st.warning("Not enough seasons of data available for this player to generate a forecast.")
    else:
        m1, m2 = st.columns(2)
        m1.metric("LSTM test MAE — predicting xG_Next (2021 season)", f"{lstm_results['MAE']:.3f}")
        m2.metric("LSTM test R2  — predicting xG_Next (2021 season)", f"{lstm_results['R2']:.3f}")

        fig, ax = plt.subplots(figsize=(9, 4))

        # Actual xG — solid blue
        ax.plot(
            history["Season"], history["xG"],
            marker="o", color="steelblue", linewidth=2,
            label="Actual xG (recorded)",
        )

        # Connector between last actual and first forecast point
        last_actual_season = history["Season"].iloc[-1]
        last_actual_xg     = history["xG"].iloc[-1]
        first_forecast     = forecast.iloc[0]

        ax.plot(
            [last_actual_season, first_forecast["Season"]],
            [last_actual_xg,     first_forecast["Forecast_xG"]],
            color="darkorange", linewidth=2, linestyle="--",
        )

        # Forecast — dashed orange
        ax.plot(
            forecast["Season"], forecast["Forecast_xG"],
            marker="o", color="darkorange", linewidth=2, linestyle="--",
            label=f"LSTM Forecast — predicted xG ({years} seasons)",
        )

        # Boundary line
        ax.axvline(
            x=last_actual_season + 0.5,
            color="grey", linestyle=":", linewidth=1.2,
            label="Forecast boundary",
        )

        ax.set_xlabel("Season")
        ax.set_ylabel("Total xG")
        ax.set_title(f"xG Trajectory + LSTM Forecast — {player}")
        ax.legend()
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.write("LSTM forecast values (predicted xG per season)")
        st.dataframe(forecast.reset_index(drop=True), use_container_width=True)


#  PAGE 5: PLAYER COMPARISON 

elif page == "Player Comparison (LSTM)":
    st.subheader("Player xG Trajectory Comparison — LSTM Forecast")
    st.write(
        "Select two players to compare their historical xG trajectories and "
        "LSTM-generated xG forecasts side by side. "
        "This enables direct comparison of predicted career development paths "
        "based on each player's statistical history."
    )
    st.caption(
        "Solid lines show actual recorded xG. Dashed lines show the LSTM-predicted xG forecast. "
        "The dotted vertical line marks the boundary between recorded and predicted seasons."
    )

    lstm_model, mean, std, lstm_results = train_lstm(player_season)

    all_players = sorted(player_season["Player"].dropna().unique())

    col1, col2, col3 = st.columns(3)
    with col1:
        player_a = st.selectbox("Player 1", all_players, index=0)
    with col2:
        player_b = st.selectbox(
            "Player 2",
            all_players,
            index=min(1, len(all_players) - 1),
        )
    with col3:
        years = st.slider("Forecast horizon (seasons)", min_value=2, max_value=5, value=4)

    history_a, forecast_a = recursive_forecast(player_a, player_season, lstm_model, mean, std, years)
    history_b, forecast_b = recursive_forecast(player_b, player_season, lstm_model, mean, std, years)

    if history_a is None or history_b is None:
        st.warning("One or both players do not have enough seasons of data for a forecast.")
    else:
        fig, ax = plt.subplots(figsize=(10, 5))

        # Player A  blue
        ax.plot(
            history_a["Season"], history_a["xG"],
            marker="o", color="steelblue", linewidth=2,
            label=f"{player_a} — Actual xG",
        )
        ax.plot(
            [history_a["Season"].iloc[-1], forecast_a["Season"].iloc[0]],
            [history_a["xG"].iloc[-1],     forecast_a["Forecast_xG"].iloc[0]],
            color="steelblue", linewidth=2, linestyle="--",
        )
        ax.plot(
            forecast_a["Season"], forecast_a["Forecast_xG"],
            marker="o", color="steelblue", linewidth=2, linestyle="--",
            label=f"{player_a} — LSTM Forecast xG",
        )

        # Player B  orange
        ax.plot(
            history_b["Season"], history_b["xG"],
            marker="s", color="darkorange", linewidth=2,
            label=f"{player_b} — Actual xG",
        )
        ax.plot(
            [history_b["Season"].iloc[-1], forecast_b["Season"].iloc[0]],
            [history_b["xG"].iloc[-1],     forecast_b["Forecast_xG"].iloc[0]],
            color="darkorange", linewidth=2, linestyle="--",
        )
        ax.plot(
            forecast_b["Season"], forecast_b["Forecast_xG"],
            marker="s", color="darkorange", linewidth=2, linestyle="--",
            label=f"{player_b} — LSTM Forecast xG",
        )

        # Forecast boundary
        boundary = max(
            history_a["Season"].iloc[-1],
            history_b["Season"].iloc[-1],
        )
        ax.axvline(
            x=boundary + 0.5,
            color="grey", linestyle=":", linewidth=1.2,
            label="Forecast boundary",
        )

        ax.set_xlabel("Season")
        ax.set_ylabel("Total xG")
        ax.set_title(f"xG Trajectory Comparison — {player_a} vs {player_b}")
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        t1, t2 = st.columns(2)
        with t1:
            st.write(f"**{player_a} — LSTM forecast xG**")
            st.dataframe(forecast_a.reset_index(drop=True), use_container_width=True)
        with t2:
            st.write(f"**{player_b} — LSTM forecast xG**")
            st.dataframe(forecast_b.reset_index(drop=True), use_container_width=True)


#  FOOTER 

st.markdown("---")
st.caption("Project by Miles McGarty (31006237) — The University of Reading")