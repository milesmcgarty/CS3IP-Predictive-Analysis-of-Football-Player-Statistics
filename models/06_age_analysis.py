# Empirical age-based xG development curve

# Derives age-band growth factors from the dataset to replace my previous assumed values in the recursive trajectory forecast (05_trajectory_visualisation.py)

# For each player-season with xG >= 1.0, compute the year-on-year percentage change in xG. Group by integer age and take the median
# Summarise into three age bands used in the forecast heuristic.

# Findings:
#   Under 25:  +8.3% median xG growth, consistent with player development
#   25 to 28:  -5.7% decline, performance plateau begins earlier than assumed
#   Over 28:   -4.1% continued decline

# These factors are used in 05_trajectory_visualisation.py and streamlit_gui.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


players = pd.read_csv("data/fbref_FinalModel_no2017.csv")
players["Age"]    = pd.to_numeric(players["Age"],    errors="coerce")
players["Season"] = pd.to_numeric(players["Season"], errors="coerce")


agg = {"Age": "mean", "Minutes": "sum", "xG": "sum"}

players_ts = (
    players.groupby(["Player", "Season"], as_index=False)
           .agg(agg)
           .sort_values(["Player", "Season"])
)

# Filter to attacking-relevant players only (xG >= 1.0)
#avoids diluting the analysis with defenders and goalkeepers whose xG changes are not meaningful for the trajectory model
players_ts = players_ts[players_ts["xG"] >= 1.0].copy()


#  YEAR-ON-YEAR xG CHANGE 

players_ts["xG_prev"] = players_ts.groupby("Player")["xG"].shift(1)
players_ts["xG_change_pct"] = (
    (players_ts["xG"] - players_ts["xG_prev"]) /
    (players_ts["xG_prev"] + 1e-8)
)

players_ts["Age_int"] = players_ts["Age"].round().astype("Int64")


#  MEDIAN BY AGE 
# Only include ages with at least 30 player-seasons for statistical stability

age_counts = players_ts.groupby("Age_int")["xG_change_pct"].count()
valid_ages  = age_counts[age_counts >= 30].index

age_growth = (
    players_ts[players_ts["Age_int"].isin(valid_ages)]
    .dropna(subset=["xG_change_pct", "Age_int"])
    .groupby("Age_int")["xG_change_pct"]
    .median()
    .reset_index()
)
age_growth.columns = ["Age", "Median_xG_Change_Pct"]

print("Age-based median xG change (year on year):")
print(age_growth.to_string(index=False))


# SUMMARY BY AGE 

young = players_ts[players_ts["Age_int"] <= 24]["xG_change_pct"].median()
peak  = players_ts[(players_ts["Age_int"] >= 25) & (players_ts["Age_int"] <= 28)]["xG_change_pct"].median()
older = players_ts[players_ts["Age_int"] > 28]["xG_change_pct"].median()

print("\nSummary by age band (used as growth factors in trajectory forecast):")
print(f"  Under 25  : {young:+.3f} ({young * 100:+.1f}%)  → growth factor {1 + young:.3f}")
print(f"  25 to 28  : {peak:+.3f}  ({peak * 100:+.1f}%)  → growth factor {1 + peak:.3f}")
print(f"  Over 28   : {older:+.3f}  ({older * 100:+.1f}%)  → growth factor {1 + older:.3f}")


#  PLOTTING THE GRAPH 

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(age_growth["Age"], age_growth["Median_xG_Change_Pct"], color="steelblue")
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.axvline(24.5, color="red", linewidth=1, linestyle="--", label="Age band boundaries")
ax.axvline(28.5, color="red", linewidth=1, linestyle="--")
ax.set_xlabel("Age")
ax.set_ylabel("Median xG Change (year on year)")
ax.set_title("Age-Based xG Development Curve — Big 5 Leagues (2018–2023)")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("age_growth_curve.png", dpi=150)
plt.show()

print("\nage_growth_curve.png saved")
